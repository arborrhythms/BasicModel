"""A sentence's looks: each a request carried down onto the sentence's
percept bank, read up again, and what it returns handed to the grammar.

A look (§21, rules 34, 37, 39, 79 and 80): the request is ``attend``'s read
of the conceptual field (:mod:`RequestRead`), over concepts; an occurrence's
activity is its salience, the request carried down by the model's way back
(:func:`Salience.reverse`), capped at its own activity. Reading the bank with that activity gives
the returned field, and the rows of the first Pi it lit most are what the
look leaves in the loop's buffer (:func:`returned`), which ``enqueue`` puts in
STM with the look's word. The request assigns selection
probabilities to the eligible words, and a retained word is lowered in
the bank's own activity over its extent.
"""
import contextlib
from typing import NamedTuple
from collections.abc import Sequence
from Memory import STMChunks, STMAttendHistory
from ValueOps import cover_loss, remember_clause, residual_field

# Places in the loop's clause records (``rem_carry``).
REM_VALID, REM_ROUND, REM_LOSS = 10, 11, 12
import torch
from torch.nn import functional as F

from BasicPercepts import WHERE_WIRES, attended_capacity, reading_scope
from MotorCortex import empty_canvas, paint_canvas
from RequestRead import at_rows, spread_once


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
    count = len(owner.basic_percepts.index)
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


def bound_content(owner, percepts, previous=None, field_caps=None, *, opening=False, row_filter=None):
    """Read the conceptual field from the percepts at this look's inventory rows."""
    rows, active = owner._active_order_zero_rows(percepts)
    binding = owner._bind_attended_concepts(active, rows, opening=opening, previous=previous, live_caps=field_caps)
    caps, inventory, _ = binding
    zero = owner._read_percept_rows(percepts, inventory[:caps[0]], publish=False, keep=False,
                                    present_only=opening, row_filter=row_filter)
    if opening and owner.percept_delay:
        previous = zero.new_zeros(owner.nVectors, zero.shape[1], 2)
    knowing, acts, selected = owner._compose_at_rows(zero, caps, inventory, packed=True, previous=previous)
    return knowing, binding, zero.detach(), acts, selected


def read_look(owner, activity, bank, fixation=None, previous=None, field_caps=None, *, opening=False, row_filter=None):
    """Read the percepts and concepts of this fixation at its own inventory seats."""
    from Understanding import ConceptualField
    percepts = owner.basic_percepts.read_bank(bank, activity, fixation=fixation)
    knowing, binding, zero, acts, selected = bound_content(
        owner, percepts, previous, field_caps, opening=opening, row_filter=row_filter)
    names = binding[2]
    wires = owner._reading_wires(bank, fixation)
    field = ConceptualField(names, knowing, percepts.where, percepts.when, None, wires)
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


def bounded(share, own):
    """A look's activity over the occurrences ``[B, occurrences]``: the
    share of its map ``[B, occurrences]`` bounded by the occurrence's own
    activity ``own`` (which takes a tie)."""
    return torch.where(share < own, share, own)


def lit_rows(perception):
    """Each row's value under a look's map, ``[R, B]``: the greatest over
    the occurrences of what the row reads there, for (``part * whole *
    at``, ``at`` carrying the occurrence's share)."""
    return perception.events[..., 0].amax(2) if perception.events.shape[2] else (
        perception.events.new_zeros(perception.events.shape[:2]))


def _attended_state(sal_map, activity):
    """Weighted ``(sought, avoided)`` ``.state`` ``[B, 2]`` from an occurrence salience map."""
    occ_state = getattr(sal_map, 'state', None)
    if occ_state is None or not activity.shape[1]:
        return activity.new_zeros((len(activity), 2))
    w = activity.clamp_min(0.).to(occ_state)
    total = w.sum(-1, keepdim=True)
    avg = (occ_state * w.unsqueeze(-1)).sum(1) / total.clamp_min(1e-6)
    return torch.where(total > 0, avg, 0.).clamp(0., 1.)


def mapped_look(model, bank, request, own, field=None, *, open=False, previous=None, field_caps=None,
                return_state=False):
    """One look of ``request`` ``[V, B, 2]`` over ``bank`` with the occurrences'
    own activity ``own`` ``[B, occurrences]`` at the current field
    ``field`` ``[V, B, readings, 2]``: the returned field, the look's
    activity over the occurrences, and each row's value under its map
    (:func:`lit_rows`). The request is carried down by the ways back over
    every occurrence (:func:`Salience.salience`, rule 79); an occurrence's
    activity is its salience bounded by its own activity; the bank is read
    once under it. Its concept evidence is the result of that reading. ``open``: attention
    is fully open (the open look, :func:`attend`), nothing is masked, and
    every occurrence is read at its own activity and ``[1, 1]`` ``.state``.
    The final result holds the reading at its inventory rows."""
    from Salience import salience
    owner = model._concept_owner()
    basic = getattr(owner, 'basic_percepts', None) if owner is not None else None
    open_state = bool(getattr(owner, 'open_state_attention', False)) if owner is not None else False
    if open:
        if (open_state and basic is not None and getattr(basic, 'state_entries', None) is not None
                and getattr(bank, 'table', None) is not None and bank.table.shape[1] > 0):
            from BasicPercepts import stamp_bank_state
            bank = stamp_bank_state(bank, own.new_ones((len(own), bank.table.shape[1], 2)), basic=basic)
        reading = read_look(owner, own, bank, opening=True)
        if return_state:
            open_s = own.new_ones((len(own), 2)) if open_state else own.new_zeros((len(own), 2))
            return reading[0], own, lit_rows(reading[1]), reading, open_s
        return reading[0], own, lit_rows(reading[1]), reading
    sal = salience(owner, bank, request, field=field, previous=previous)
    share = sal.events
    activity = bounded(share, own)
    if (basic is not None and getattr(basic, 'state_entries', None) is not None
            and getattr(sal, 'state', None) is not None and getattr(bank, 'table', None) is not None):
        from BasicPercepts import stamp_bank_state
        bank = stamp_bank_state(bank, sal.state, basic=basic)
    row_filter = sal.row_lanes if open_state else None
    reading = read_look(owner, activity, bank, previous=previous, field_caps=field_caps, row_filter=row_filter)
    if return_state:
        return reading[0], activity, lit_rows(reading[1]), reading, _attended_state(sal, activity)
    return reading[0], activity, lit_rows(reading[1]), reading


def look(model, bank, request, own, field=None, *, open=False):
    """Publish a look as the current conceptual field."""
    owner = model._concept_owner()
    owner._open_read()
    concepts, activity, lit, reading = mapped_look(model, bank, request, own, field, open=open)
    publish_look(owner, reading)
    return concepts, activity, lit


def extent_of(bank, activity, readings):
    """The readings a look holds, ``[B, readings]``: those with an
    occurrence active in it."""
    lit = activity > 0
    return (reading_scope(bank, readings) & lit[:, None]).any(-1)


def word_activity(field, concepts, known, extent, own, bank, general=False):
    """Each word's activity in a look's returned set, ``[B, W]``: a word
    with a word concept, that concept's value at its reading (for less
    against), where the look holds the reading. A word with no word concept
    has no concept to return it; it is read whole, at its events' own
    activity in the bank, where the look returned no word. ``-inf`` where a
    word was not found."""
    B, W = concepts.shape
    ids = field.concept_ids
    ids = ids[:, None].expand(-1, B) if ids.ndim == 1 else ids
    evidence = field.evidence[:, :, :W]                                   # [S, B, W, 2]
    value = (evidence[..., 0] - evidence[..., 1])                         # [S, B, W]
    match = (ids[:, :, None] == concepts[None]) & (concepts[None] >= 0)    # [S, B, W]
    has_match = match.any(0)
    concept = torch.where(match, value.to(torch.float32), 0.).amax(0)
    presence = torch.where(reading_scope(bank, W), own[:, None], 0.).amax(-1)
    width = min(W, extent.shape[1])
    inside = F.pad(extent[:, :width], (0, W - width))
    word = torch.where(known & inside & has_match & (concept > 0), concept, -torch.inf)
    # If unsupervised updates drove every known word's concept evidence down to
    # zero while it still lies inside the look's extent with perceptual presence,
    # fall back to perceptual presence so attend() does not spin out the budget.
    fallback = torch.where(known & inside & has_match & (presence > 0) & (concept >= 0),
                           presence.to(torch.float32), -torch.inf)
    word = torch.where(torch.isfinite(word).any(-1, keepdim=True), word, fallback)
    unknown = torch.where(~known & (presence > 0), presence.to(torch.float32), -torch.inf)
    if general:
        return torch.where(known, word, unknown)
    found = torch.isfinite(word).any(-1, keepdim=True)
    return torch.where(found, word, unknown)


def narrow(model, bank, request, own, concepts, known, eligible, field=None, previous=None, field_caps=None,
           return_state=False):
    """Read the requested field at the current field ``field`` and score the
    still eligible occurrences on it; with them, the look's activity over
    the occurrences and each row's value under its map."""
    rows = model.request_read.rows
    general = len(request) > rows
    # A located hypothesis has the query's spatial log weight and the
    # returned whole's content evidence. Apply the spatial weight once.
    # Feeding it through the percept detector as well could hide a real
    # occurrence before its evidence is compared to the expectation.
    options = {} if previous is None else dict(previous=previous)
    if field_caps is not None:
        options['field_caps'] = field_caps
    if return_state:
        options['return_state'] = True
        field, activity, lit, reading, look_state = mapped_look(
            model, bank, request[:rows], own, field, **options)
    else:
        field, activity, lit, reading = mapped_look(model, bank, request[:rows], own, field, **options)
        look_state = None
    width = concepts.shape[1]
    held = extent_of(bank, activity, field.evidence.shape[2])
    extent = held[:, :width] & eligible.any(-1, keepdim=True)
    evidence = word_activity(field, concepts, known, extent, own, bank, general)
    if general:
        from RequestRead import spatial_match
        prior = spatial_match(bank, request[rows:, :, 0].T, readings=field.evidence.shape[2])
        evidence = evidence + prior[:, :width]
    scores = evidence.masked_fill(~eligible, -torch.inf)
    if general:
        # Keep the field under the same spatial constraint for the following
        # look. Eligibility and the production of evidence preceded this cap.
        # Word eligibility governs the word choices. Other observed readings
        # (including image pixels) also participate in the next field.
        valid_sup = torch.cat((scores.isfinite(), held[:, width:]), 1)
        located = prior.masked_fill(~valid_sup, -torch.inf)
        best = torch.where(valid_sup.any(1, keepdim=True), located.amax(1, keepdim=True), 0.)
        strength = (located - best).exp()
        field = field.scaled_at_locations(strength)
        # The retained percepts carry location too. Apply the request before
        # pooling repeated percept identities across their distinct occurrences.
        observed = reading[1]
        if observed.events.shape[2]:
            locations = spatial_match(bank, request[rows:, :, 0].T)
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
    gone = (bank.token == index[:, None]) & rows[:, None] & (index[:, None] >= 0)
    return torch.where(gone, 0., own)


def attend(model, units, *, open=False):
    """Predict one located concept from the open field and STM context,
    ``units`` ``[B, ...]``. With ``open`` attention is fully open: the
    request is the open one (:func:`open_request`) for the ``B`` streams,
    whatever the read would ask, and the read is not run: the open look
    (:meth:`Attends.begin`)."""
    if open:
        return open_request(model, units)
    att_net = getattr(model, 'attention_network', None)
    if att_net is not None:
        return att_net.sensory_request(units)
    return model.request_read(units)


def open_request(model, like):
    """The open request ``[V + location, B, 2]`` for the ``B`` streams of
    ``like`` ``[B, ...]``: every concept asked for at one, nothing asked
    against and no place asked."""
    owner = model._concept_owner()
    read = getattr(model, 'request_read', None)
    V = int(owner.nVectors) if read is None else read.rows
    from BasicPercepts import WHERE_WIRES, WHEN_WIRES
    place = 0 if read is None else 2 * WHERE_WIRES + WHEN_WIRES
    request = torch.zeros(V + place, len(like), 2, device=like.device)
    request[:V, :, 0] = 1.
    return request


def open_look(model, sid):
    """The open look's descent (:meth:`Attends.begin` makes its read, place,
    slot and trace at each path's look zero): after the opening has read the
    sentence up through every order
    (:meth:`Spaces.ConceptualSpace.cs_forward_content`) and primed once
    (:func:`SentenceField.primed`), attention fully open, what goes down is
    every active concept's value after priming, by the model's way back
    (:func:`Salience.reverse`, in :func:`FieldReverse.reverse`) to the
    percepts. That descent is the sentence's reconstruction, made once a
    sentence, its gradient on every weight it passes."""
    from SentenceField import reconstruction
    return reconstruction(model, model._sentence_open_fields[int(sid)])


def request_occurrences(model, bank, request, own, eligible, field=None):
    """The neural request's scores at every observed occurrence of the
    sentence, its map made at the current field ``field`` ``[V, B, readings,
    2]`` as a look's is."""
    from RequestRead import spatial_match
    from Salience import salience
    rows = model.request_read.rows
    share = salience(model._concept_owner(), bank, request[:rows], field=field).events
    activity = bounded(share, own)
    score = activity
    responsive = score > 0
    if request.shape[0] > rows:
        prior = spatial_match(bank, request[rows:, :, 0].T)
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


class LookFields(Sequence):
    """Read a particular field from a completed or active path's STM tensors."""
    def __init__(self, opening, history, count, where, when, wires):
        self.opening, self.columns, self.count = opening, history.observations, count
        self.where, self.when, self.wires = where, when, wires

    def mapped(self, change):
        """These fields with ``change`` applied to each tensor holder: how
        the sentence boundary takes the graph from what a path's looks keep
        (:func:`SentenceBoundary.detached`)."""
        other = object.__new__(LookFields)
        other.opening, other.columns, other.count = change(self.opening), change(self.columns), self.count
        other.where, other.when, other.wires = change(self.where), change(self.when), change(self.wires)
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
    """The field, observations and STM look history carried to the next round."""
    own: torch.Tensor
    memory: torch.Tensor
    observed: torch.Tensor | None
    current: torch.Tensor
    delimiter_context: torch.Tensor
    where: torch.Tensor
    observations: torch.Tensor | None
    previous: torch.Tensor | None
    history: STMAttendHistory

    def cognitive_state(self, opened=None, *, tail_seats=None, bind_slots=0):
        """Return the unified symbolic :class:`CognitiveState` view of this round."""
        from CognitiveState import CognitiveState

        base = self.current
        op_t = base if opened is None else opened
        b_slots = max(0, int(bind_slots))
        if tail_seats is not None and b_slots > 0:
            ts = tail_seats.to(device=base.device, dtype=base.dtype)
            symbols = torch.cat((base, ts), dim=1)
            pad_zeros = base.new_zeros((base.shape[0], b_slots, base.shape[2]))
            return CognitiveState(
                symbols=symbols,
                primed=torch.cat((self.memory, pad_zeros), dim=1),
                observed=(None if self.observed is None else torch.cat((self.observed, pad_zeros), dim=1)),
                previous=(None if self.previous is None else torch.cat((self.previous, pad_zeros), dim=1)),
                opened=torch.cat((op_t, pad_zeros), dim=1),
                base_symbols=int(base.shape[1]),
                bind_slots=b_slots,
            )
        return CognitiveState(
            symbols=base,
            primed=self.memory,
            observed=self.observed,
            previous=self.previous,
            opened=op_t,
        )

    def with_cognitive(self, cog):
        """Return an updated ``LookInputs`` reflecting ``cog``'s symbolic tensors."""
        if cog.base_symbols == 0 and cog.bind_slots == 0:
            return self._replace(
                current=cog.symbols,
                memory=cog.primed,
                observed=cog.observed,
                previous=cog.previous,
            )
        base = cog.effective_base
        return self._replace(
            current=cog.symbols[:, :base],
            memory=None if cog.primed is None else cog.primed[:, :base],
            observed=None if cog.observed is None else cog.observed[:, :base],
            previous=None if cog.previous is None else cog.previous[:, :base],
        )


class LoopOperators(NamedTuple):
    """A path's compose loop as its cost reads it (:meth:`Attends.operators`)."""
    rounds: torch.Tensor
    dones: torch.Tensor
    first_done: torch.Tensor
    failed: torch.Tensor | None = None
    # The row's one output as its cost reads its length
    # (``WholePaths.answer_length``): ``(length [B], capacity)``, the columns
    # it is read from (:meth:`Attends.output_readings`) of every column it can
    # be painted in. ``None`` where the looks kept no STM.
    answer: tuple | None = None




class AttendBuffer(NamedTuple):
    """What a row's last look left, carried in the loop's state and replaced
    by its next look. Motor state travels across looks independently. A look writes
    nothing to STM; ``enqueue`` puts the buffer's unit on the tree with its
    percepts."""
    # The unit the look took and no push has placed, ``[B]`` (``-1`` none: no
    # look yet, a look that found none, a delimiter, a unit pushed).
    unit: torch.Tensor
    # The rows of the first Pi the look returned and their activity, ``[B, A]``.
    percepts: torch.Tensor
    activity: torch.Tensor
    # The fragment the look read with its unit (:func:`FragmentRead.take`,
    # with ``index``), where one runs.
    fragment: dict | None
    # What ``act`` has painted of the row's one output: the readings of each
    # entry it took off the tree and generated down to the basic percepts
    # (:meth:`Attends._generate`), side by side, and how many
    # (:meth:`Memory.STMChunks.paint`). ``None`` where the path has no tree.
    painted: tuple | None = None
    # The ``(sought, avoided)`` ``.state`` stamped at the last ``attend()``
    # look, ``[B, 2]``, or ``None``. Zero at open attention.
    state: torch.Tensor | None = None


class Attends:
    """One path's looks and grammar decisions; words arrive on demand."""
    _allow_prefix_resume = True

    def __init__(self, model, walk, sid, present, *, prior=None, draw=None, forget=None):
        self.model, self.walk, self.sid, self.present = model, walk, sid, present
        self.prior, self.draw = prior, draw
        # One choice of the compose loop at each round (attend or done),
        # and one decision at each look taken.
        self._opening = None
        self._field_count = self._decision_count = 0
        self._compose_rounds, self._look_inputs, self._round_count, self._failed_ops = None, None, 0, None
        self._eager_round_meta = None
        self._eager_turn_int = None
        self._lit_symbols_cache = None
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
        # pushes kept there (:meth:`Memory.STMChunks.forget_percepts`); what
        # STM holds of the units pushed as the rounds end, and the field at
        # done made from it (field_at_done).
        self.compose_state = None
        self._forget = forget
        self._stack = self._held = self._painted = self.done_field = None
        self._round_branch_hint = None
        self._prefix_checkpoints = None
        self._final_receipts = None
        self._round_log_ref = None
        self._node_rows_cache = None
        self._hop_safe = True

    @property
    def fields(self):
        """Report the opening and views of the narrowed looks held in this path's STM."""
        if self._opening is None:
            return ()
        if not self._field_count:
            return (self._opening,)
        s = self._walk_state
        return LookFields(self._opening, self._look_inputs.history, self._field_count,
                          s.bank.where, s.bank.when, s.found_where)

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
        return self.walk.reading()

    def _supplied_order(self, state):
        """Resolve the lesson against this sentence once at its opening."""
        if self.supplied is None:
            return None
        words = torch.where(state.delimiters[..., None], 0, state.spans)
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
        # A delimiter is read at its look and is never a unit to push.
        stands = found & state.delimiters.gather(1, word[:, None])[:, 0]
        unknown = found & ~stands & ~state.known.gather(1, word[:, None])[:, 0]
        unit = found & ~stands & (~unknown | torch.isfinite(words.gather(1, word[:, None])[:, 0]))
        state.descended = state.descended | ((word_slots == word[:, None]) & unknown[:, None])
        state.record(word, torch.zeros_like(stands), stands)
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
        ``enqueue`` can place (``[B]``; a delimiter is read here and is none),
        and what the next request reads of this look: with no unit delay,
        ``memory``, the field at the reading taken spread once; with it,
        ``primed``, the path's kept field ``(observed, trace)``: the field
        observed at the reading taken (the delay) and what the look's cycle
        leaves, masked on the way down by what ``request`` asked
        (:func:`RequestRead.prime`); ``memory`` is the trace. Where the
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
        stm = model.conceptualSpace.stm.model_state
        previous = stm.look_history
        try:
            self.begin(stack)
            if self._walk_state is not None:
                owner = self._walk_state.owner
                rows = self._walk_state.bank.rows
                self._native_field_caps = (
                    owner._bucketed_look_field_caps(rows)
                    if getattr(model, '_compiled_sentence_regions', None)
                    else owner._look_field_caps(rows))
                if not torch.compiler.is_compiling():
                    owner._mark_owner_sparse_dynamic(self.present.device)
                self._run_compose_loop()
            return self.end()
        finally:
            stm.look_history = previous
            self.compose_state = None

    @staticmethod
    def _should_record_look_requests(model):
        explicit = getattr(model, '_record_look_requests', None)
        if explicit is not None:
            return bool(explicit)
        return not (model.training and getattr(model, '_sentence_training', False))

    def _record_look_requests(self):
        return Attends._should_record_look_requests(self.model)

    def _reserve_look_history(self, inputs):
        """Size STM's turn columns from the native concept field and the occurrence bank."""
        s, walk = self._walk_state, self.walk
        budget = walk.history.actions.shape[1]
        batch, words = walk.known.shape
        width = sum(self._native_field_caps)
        ids, score, flag = walk.spans, walk.keys, self.present
        observations = dict(ids=ids.new_full((budget, width, batch), -1),
            evidence=score.new_zeros(budget, width, batch, s.bank.where.shape[1], 2),
            extent=flag.new_zeros(budget, batch, words), active=flag.new_zeros(budget, batch),
            seats=ids.new_zeros(budget), shared=flag.new_zeros(budget))
        if self.model.training and s.forecasts is not None:
            observations.update({name: score.new_zeros(budget) for name in ('concepts', 'symbols', 'percepts')})
            if self.model._sentence_training:
                observations['kind_forecast'] = score.new_zeros(budget, batch, len(s.forecasts.higher_rows))
        if self.look_credit is not None and s.bank.surface_width and self.look_credit.observed.shape[-1]:
            observations.update(error=score.new_zeros(budget, batch), mass=score.new_zeros(budget, batch),
                                scored=flag.new_zeros(budget, batch))
        if s.forecasts is not None:
            observations['surprise'] = score.new_zeros(budget, batch, 2)
        # At each round: whether the row pushed and the unit it pushed
        # (``-1`` none), and its look's scores (plus request outside training).
        decisions = dict(pushed=flag.new_zeros(budget, batch), word=ids.new_full((budget, batch), -1),
            scores=score.new_zeros(budget, batch, words))
        if Attends._should_record_look_requests(self.model):
            from BasicPercepts import WHERE_WIRES, WHEN_WIRES
            request_width = s.read.rows + (2 * WHERE_WIRES + WHEN_WIRES if self.supplied is None else 0)
            decisions['request'] = score.new_zeros(budget, request_width, batch, 2)
        if s.fragments:
            decisions.update(fragment_kind=ids.new_full((budget, batch), -1), fragment=flag.new_zeros(budget, batch, words))
        return inputs.history._replace(observations=observations, decisions=decisions)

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
        return AttendBuffer(none, percepts, kept, fragment, None, kept.new_zeros((len(self.present), 2)))

    def _enqueue(self, state, inputs, buffer, pushing, grammar, arrive):
        """``enqueue``: in the rows ``pushing`` the unit the buffer holds is
        put on the tree as a leaf (the grammar's arrival), with the percepts
        its look returned in the leaf's chunk; the unit is marked read and
        lowered in the bank, and the buffer holds it no more. A fragment
        read with it is its node, the other words of its run read with it.
        Returns the reading's ``own``, the buffer, the grammar's state, the
        arrival's receipt, the rows that pushed, the unit each pushed and
        the fragment columns of the round's record."""
        from torch.utils._pytree import tree_map
        s = self._walk_state
        unit, percepts, activity, fragment = buffer[:4]
        pushing = pushing & (unit >= 0)
        word = torch.where(pushing, unit, -1)
        # The arrival reads the word as read: its value is the reading's.
        stm0, lang0, feedback0 = grammar[2]
        if stm0 is not None and len(stm0) > STMChunks.RECENCY:
            need_evict = pushing & ~STMChunks.room(stm0) & (stm0[STMChunks.DEPTH] > 0)
            victim = STMChunks.lowest_recency_root(stm0)
            ev_slots = torch.arange(stm0[STMChunks.STACK].shape[1], device=victim.device)[None]
            stm0 = STMChunks.clear(stm0, (need_evict & (victim >= 0))[:, None] & (ev_slots == victim[:, None]))
            grammar = (*grammar[:2], (stm0, lang0, feedback0), *grammar[3:])
        state.record(word.clamp_min(0), pushing)
        advanced, receipt = arrive(word, pushing, state, fragment, *grammar)
        active = pushing.any()
        grammar = tree_map(lambda old, new: torch.where(active, new, old)
                           if torch.is_tensor(old) else old, grammar, advanced)
        stm, lang, feedback = grammar[2]
        stm, _ = STMChunks.hold(stm, percepts, activity, pushing, self._held_slot(stm, pushing, word))
        if buffer.state is not None and stm is not None:
            stm = STMChunks.set_slot_state(stm, self._held_slot(stm, pushing, word), buffer.state, pushing)
        grammar = (*grammar[:2], (stm, lang, feedback), *grammar[3:])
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
        buffer = AttendBuffer(torch.where(pushing, -1, unit), percepts, activity, fragment, buffer.painted, buffer.state)
        return own, buffer, grammar, receipt, pushing, word, record

    def _no_push(self, state, buffer):
        """What :meth:`_enqueue` returns of a round where no row pushes: the
        rows that pushed (none), the unit each pushed (none) and the
        fragment columns of the round's record."""
        s = self._walk_state
        unit, fragment = buffer[0], buffer[3]
        pushing = torch.zeros_like(unit, dtype=torch.bool)
        word = torch.full_like(unit, -1)
        record = {}
        if fragment is not None:
            record = dict(fragment_kind=torch.full_like(fragment['kind'], -1),
                          fragment=fragment['run'] & pushing[:, None])
        elif s.fragments:
            record = dict(fragment_kind=torch.full_like(word, -1), fragment=torch.zeros_like(state.known))
        return pushing, word, record

    def _prefix_resume_round(self, budget):
        """Return the earliest round > 0 at which an explore path departs, or 0 for full replay."""
        if not (self._allow_prefix_resume and getattr(self.model, '_allow_prefix_resume', True)):
            return 0
        prior = self.prior
        if prior is None or self.draw is None:
            return 0
        checkpoints = getattr(prior, '_prefix_checkpoints', None)
        if not checkpoints:
            return 0
        draw = self.draw
        compose_round = draw.get('compose_round')
        has_compose = (torch.zeros_like(self.present) if compose_round is None
                       else (compose_round >= 0) & self.present)
        at_attention = draw['attention_round']
        at_close = draw.get('close_round', torch.full_like(at_attention, -1))
        prior_rounds = prior._round_count
        dep = torch.where(at_close >= 0, at_close,
                          torch.where(at_attention >= 0, at_attention, prior_rounds))
        min_dep = torch.where(self.present, dep, prior_rounds + 1).amin()
        has_compose_flag, has_active, start_round = torch.cat((
            has_compose.any().long().reshape(1),
            self.present.any().long().reshape(1),
            min_dep.long().reshape(1),
        )).tolist()
        if has_compose_flag or not has_active:
            return 0
        if 0 < start_round < len(checkpoints) and start_round <= prior_rounds and start_round <= budget:
            return int(start_round)
        return 0

    def _act(self, inputs, acting, painted, *, buffer=None, pool_tail=None):
        """``act()`` as a client of live symbols: map live ``CognitiveState``
        (both base symbols and reserved ``bind``/``dequeue`` tail seats) via the
        learned :class:`MotorCortex.MotorNetwork` into one motor brush stroke and
        accumulate it onto the ``MotorCortex`` canvas ``painted``. Never pops or
        requires STM entries, so details understood in live cognition are spoken
        even when omitted from STM / saved WFFs."""
        from CognitiveState import CognitiveState
        from Salience import reverse

        s = self._walk_state
        owner = s.owner
        if isinstance(inputs, CognitiveState):
            cog = inputs
            where = None
        else:
            tail_active = pool_tail is not None and s.bind_slots > 0
            cog = inputs.cognitive_state(
                s.held,
                tail_seats=pool_tail if tail_active else None,
                bind_slots=s.bind_slots if tail_active else 0,
            )
            where = inputs.where
            if buffer is not None and buffer.percepts is not None and buffer.activity is not None:
                has_sensory = (buffer.percepts >= 0).any(-1)
                if torch.compiler.is_compiling() or bool(has_sensory.any()):
                    all_rows = torch.arange(int(owner.nVectors), device=cog.symbols.device)
                    sensory = _buffer_concepts(
                        owner,
                        AttendBuffer(None, buffer.percepts, buffer.activity, None, None),
                        all_rows,
                        cog.symbols,
                        include_delay=False,
                    ).squeeze(2).transpose(0, 1).to(cog.symbols)
                    sw = sensory.shape[1]
                    base_sym = cog.symbols
                    for_blended = torch.where(
                        has_sensory[:, None],
                        0.5 * (base_sym[:, :sw, 0] + sensory[:, :, 0]),
                        base_sym[:, :sw, 0],
                    )
                    blended = torch.stack((for_blended, base_sym[:, :sw, 1]), dim=-1)
                    cog = cog._replace(symbols=torch.cat((blended, base_sym[:, sw:]), dim=1))

        motor_net = getattr(s, 'motor_network', None)
        text_grid = getattr(s, 'motor_text_grid', None)
        if motor_net is not None:
            stroke = motor_net.stroke(
                owner,
                cog,
                where=where,
                count=painted[3],
                capacity=painted[0].shape[1],
                acting=acting,
                text_grid=text_grid,
            )
        else:
            sym = cog.symbols[:, :int(owner.nVectors), :]
            B = int(sym.shape[0])
            rows = range(len(owner.basic_percepts.index))
            lit = reverse(owner, sym.transpose(0, 1).unsqueeze(2), rows, charted=True, present_only=True)
            percepts, strength = strongest(rows, lit.squeeze(2))
            act_mask = acting.reshape(-1).bool().to(percepts.device)
            percepts = torch.where(act_mask[:, None], percepts, -1)
            strength = torch.where(act_mask[:, None], strength, 0)
            if text_grid is not None and text_grid.shape[0] > 0:
                grid = text_grid.to(device=sym.device, dtype=sym.dtype)
                if where is not None and where.shape[-1] == 2:
                    w_span = where[:, 0, :] if where.ndim > 2 else where
                    valid_w = (w_span[:, 0] >= 0).to(sym.device)
                    idx = w_span[:, 0].to(device=sym.device, dtype=torch.long).clamp(0, grid.shape[0] - 1)
                    stride = max(1, min(4, int(grid.shape[0]) // max(1, int(painted[0].shape[1]))))
                    c_idx = (painted[3].reshape(-1)[:B].to(device=sym.device, dtype=torch.long) * stride).clamp(
                        0, grid.shape[0] - 1
                    )
                    stroke_where = torch.where(valid_w[:, None], grid.index_select(0, idx), grid.index_select(0, c_idx))
                elif where is not None and where.shape[-1] == WHERE_WIRES:
                    w_in = (where[:, 0, :] if where.ndim > 2 else where).to(device=sym.device, dtype=sym.dtype)
                    valid_w = w_in.ne(0).any(-1)
                    stride = max(1, min(4, int(grid.shape[0]) // max(1, int(painted[0].shape[1]))))
                    c_idx = (painted[3].reshape(-1)[:B].to(device=sym.device, dtype=torch.long) * stride).clamp(
                        0, grid.shape[0] - 1
                    )
                    stroke_where = torch.where(valid_w[:, None], w_in, grid.index_select(0, c_idx))
                else:
                    stride = max(1, min(4, int(grid.shape[0]) // max(1, int(painted[0].shape[1]))))
                    c_idx = (painted[3].reshape(-1)[:B].to(device=sym.device, dtype=torch.long) * stride).clamp(
                        0, grid.shape[0] - 1
                    )
                    stroke_where = grid.index_select(0, c_idx)
            elif where is not None and where.shape[-1] == WHERE_WIRES:
                stroke_where = (where[:, 0, :] if where.ndim > 2 else where).to(device=sym.device, dtype=sym.dtype)
            else:
                stroke_where = sym.new_zeros((B, WHERE_WIRES))
            stroke_where = torch.where(act_mask[:, None], stroke_where.to(percepts.device), 0)
            stroke = (percepts[:, None, :], strength[:, None, :].to(sym.dtype), stroke_where[:, None, :].to(sym.dtype))
        return paint_canvas(painted, stroke)

    def _way_back(self, readings):
        """What an entry holds, taken down to the basic percepts: the rows
        of every basic percept and the presence the model's way back gives
        each from each column of ``readings``, ``[R, B, C]``. Each column is
        read up to its concepts as a look's field is (:func:`slot_readings`)
        and those concepts go down :func:`Salience.reverse`."""
        from Salience import reverse
        from SentenceField import inventory
        owner = self._walk_state.owner
        percepts, activity, where = readings
        B, C, _ = percepts.shape
        field = slot_readings(self.model, percepts, activity, where)
        seats = inventory(owner, field)
        evidence = field.evidence[:, :B].clamp(0., 1.)                                    # [S, B, C, 2]
        S, V = evidence.shape[0], int(owner.nVectors)
        seats = seats[:, None].expand(S, B) if seats.ndim == 1 else seats[:, :B]
        index = torch.where(seats >= 0, seats, V)[:, :, None, None].expand_as(evidence)
        concepts = evidence.new_zeros(V + 1, B, C, 2).scatter_reduce(0, index, evidence, 'amax')[:V]
        rows = range(len(owner.basic_percepts.index))
        return rows, reverse(owner, concepts, rows, charted=True)

    def _visualize_entry(self, readings):
        """Visualize an STM entry: the top-down half of cognition. What the entry
        holds (:meth:`Memory.STMChunks.act`) goes down the model's way back
        (:meth:`_way_back`) and lights the attended buffer, the sensory
        field a look fills."""
        rows, values = self._way_back(readings)
        return strongest(rows, values.amax(-1))

    def _field_step(self, name, selected, stm, inputs, buffer):
        """One selected projection on the physical concept seats, shared by subsequent rounds."""
        import IntensionProcess
        from Salience import past, rows_asked, rows_asked_lanes
        owner = self._walk_state.owner
        current = inputs.current
        field = current.transpose(0, 1).unsqueeze(2)
        rows = torch.arange(field.shape[0], device=field.device)
        quantize = bool(getattr(self._walk_state, 'quantize_unidentified', True))
        if name == 'apply':
            presented = IntensionProcess.present_stm_root(owner, stm, current, quantize_unidentified=quantize)
            field = IntensionProcess.apply(owner, field, presented, combine='add')
        elif name == 'extend':
            field = IntensionProcess.extend(owner, field, stm=stm, quantize_unidentified=quantize)
        elif name == 'intend':
            field = IntensionProcess.intend(owner, field)
        elif name in ('intersection', 'union'):
            rhs_prev = (
                inputs.previous.transpose(0, 1).unsqueeze(2).to(field)
                if inputs.previous is not None else torch.zeros_like(field)
            )
            if stm is not None:
                stm_seed = IntensionProcess.present_stm_root(owner, stm, current, quantize_unidentified=quantize)
                rhs_stm = IntensionProcess.extend(owner, stm_seed)
                rooted = STMChunks.root(stm) >= 0
                rhs = torch.where(rooted[None, :, None, None], rhs_stm, rhs_prev)
            else:
                rhs = rhs_prev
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
            arity = owner.concept_temporal_arity().to(field.device)[:field.shape[0]]
            kind = (arity == (1 if name == 'noun' else 2))[:, None, None]
            strength = torch.where(kind, field[..., 0], torch.full_like(field[..., 0], -1.))
            best = strength.argmax(0, keepdim=True)
            keep = kind & (rows[:, None, None] == best) & (field[..., 0] > 0)
            field = torch.where(keep[..., None], field, torch.zeros_like(field))
        elif name == 'imagine':
            # The general top-down operation: the active concepts fall through
            # every order, and what they light fills the sensory buffer.
            field = IntensionProcess.process(owner, field, include_wholes=False, include_parts=True)
            if buffer is not None:
                percepts = range(len(owner.basic_percepts.index))
                values = rows_asked_lanes(owner.order_zero, percepts, field, charted=True, known=past(owner, field[..., 0]))
                lit, strength = strongest(percepts, values.squeeze(2))
                buffer = buffer._replace(unit=torch.where(selected, -1, buffer.unit),
                    percepts=torch.where(selected[:, None], lit.to(buffer.percepts), buffer.percepts),
                    activity=torch.where(selected[:, None], strength.to(buffer.activity), buffer.activity))
        elif name == 'conceptualize':
            zero = _buffer_concepts(owner, buffer, rows, current, include_delay=True)
            width = zero.shape[0]
            field = torch.cat((zero, torch.zeros_like(field[width:])))
        elif name == 'visualize':
            percepts = range(len(owner.basic_percepts.index))
            values = rows_asked_lanes(owner.order_zero, percepts, field, charted=True, known=past(owner, field[..., 0]))
            lit, strength = strongest(percepts, values.squeeze(2))
            viz_fn = getattr(self, '_visualize_entry', None)
            if stm is not None and callable(viz_fn):
                readings = STMChunks.act(stm, selected)
                root_lit, root_str = viz_fn(readings)
                use_root = (STMChunks.root(stm) >= 0) & (readings[0] >= 0).any((-1, -2))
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
        from Attention import SentenceReading
        from Models import _carries_with_grad
        from torch.utils._pytree import tree_flatten, tree_map, tree_unflatten
        s, walk = self._walk_state, self.walk
        open_state, arrive, close_state, record, take_round, closing_cap, self._rules_open = self.compose_state
        budget = walk.history.actions.shape[1]
        capturing = torch.compiler.is_compiling()
        enabled_tree = self.model.languageSpace.enabled_tree_operators() if capturing else None
        # ``syntacticOrder``: the most closing rounds a row takes (0: the
        # budget alone bounds them).
        self._closing_cap = int(closing_cap)
        # Combining two cotangents before an autocast backward rounds differently
        # from replaying each path and then accumulating its parameter gradients.
        save_prefix = (not capturing and self.prior is None
                       and self._allow_prefix_resume and getattr(self.model, '_allow_prefix_resume', True)
                       and not (torch.is_grad_enabled() and torch.is_autocast_enabled(self.present.device.type))
                       and bool(getattr(self.model, 'explore_paths', 0)))
        prefix_checkpoints = [None] if save_prefix else None
        start_round = 0 if capturing else self._prefix_resume_round(budget)
        self._eager_round_meta = None
        if not capturing and self.prior is not None and self.prior._compose_rounds is not None:
            prior_cr = self.prior._compose_rounds
            at_att = self.draw['attention_round']
            at_close_t = self.draw.get('close_round')
            max_t = prior_cr.turn - 1
            max_t = torch.where(at_att >= 0, max_t.minimum(at_att), max_t)
            if at_close_t is not None:
                max_t = torch.where(at_close_t >= 0, max_t.minimum(at_close_t - 1), max_t)
                meta_vals = torch.cat((max_t.amax().reshape(1), at_close_t.reshape(-1))).tolist()
                max_replay_turn = int(meta_vals[0])
                close_dep_turns = frozenset(int(v) for v in meta_vals[1:] if v >= 0)
            else:
                max_replay_turn = int(max_t.amax().item()) if max_t.numel() else -1
                close_dep_turns = frozenset()
            self._eager_round_meta = (int(self.prior._round_count), close_dep_turns, max_replay_turn)
        if start_round > 0:
            ckpt = self.prior._prefix_checkpoints[start_round]
            (ckpt_rounds, ckpt_inputs_head, ckpt_errors, ckpt_active, ckpt_occurrences,
             ckpt_reading, ckpt_grammar, ckpt_prediction, ckpt_slots, ckpt_buffer,
             ckpt_round_log, ckpt_obs_grads, ckpt_rec_grads, ckpt_pool_carry, ckpt_rem_carry) = ckpt
            grammar_open, _ = open_state()
            grammar = ckpt_grammar
            if len(grammar) == 9:
                at_close = self.draw.get('close_round', torch.full_like(self.draw['attention_round'], -1))
                rereads = self.draw['narrowing'] | (at_close >= 0)
                compounds = (
                    torch.where(rereads[:, None, None], grammar[6][0], grammar_open[6][0]),
                    torch.where(rereads[:, None], grammar[6][1], grammar_open[6][1]),
                )
                grammar = (*grammar[:6], compounds, grammar[7], grammar_open[8])
            prior_history = self.prior._look_inputs.history
            def _slice_reset(col, fill, grad_prefix=None):
                prefix = grad_prefix if grad_prefix is not None else col[:start_round].detach()
                rest = prefix.new_full((col.shape[0] - start_round, *prefix.shape[1:]), fill)
                return torch.cat((prefix, rest), dim=0)
            observations = {
                name: _slice_reset(col, -1 if name == 'ids' else 0, ckpt_obs_grads.get(name))
                for name, col in prior_history.observations.items()
            }
            decisions = {
                name: _slice_reset(col, -1 if name in ('word', 'fragment_kind') else 0)
                for name, col in prior_history.decisions.items()
            }
            history = STMAttendHistory(
                ckpt_occurrences,
                observations,
                decisions,
                ckpt_errors.clone(),
                ckpt_active.clone(),
            )
            inputs = LookInputs(*ckpt_inputs_head, history)
            if inputs.where is not None:
                s.observation.last_where = inputs.where
            if getattr(self, '_round_log_ref', None) is not None:
                self._round_log_ref[0] = None if ckpt_round_log is None else ckpt_round_log.clone()
            receipts = tree_map(
                lambda col, grad_prefix: torch.cat((
                    grad_prefix if grad_prefix is not None else col[:start_round].detach(),
                    col.new_zeros((col.shape[0] - start_round, *(grad_prefix.shape[1:] if grad_prefix is not None else col.shape[1:]))),
                ), dim=0),
                self.prior._final_receipts,
                ckpt_rec_grads,
            )
            state = object.__new__(SentenceReading)
            state.__dict__.update(walk.__dict__)
            state.accepted, state.descended, state.values = ckpt_reading
            state.history = inputs.history.occurrences
            state.taken = state.history.turn
            self._eager_turn_int = None if capturing else start_round
            rounds = self._choose_round(state, ckpt_rounds, inputs, grammar[2][0], ckpt_slots, grammar, ckpt_buffer,
                                        pool_carry=ckpt_pool_carry, rem_carry=ckpt_rem_carry)
            initial = (rounds, inputs, ckpt_reading, grammar, receipts, ckpt_prediction, ckpt_slots, ckpt_buffer,
                       ckpt_pool_carry, ckpt_rem_carry)
            if int(getattr(self.model, 'explore_paths', 0)) <= 1:
                self.prior._prefix_checkpoints = None
                self.prior._final_receipts = None
        else:
            if self.prior is not None and int(getattr(self.model, 'explore_paths', 0)) <= 1:
                self.prior._prefix_checkpoints = None
                self.prior._final_receipts = None
            grammar, report = open_state()
            inputs = self._look_inputs
            inputs = inputs._replace(history=self._reserve_look_history(inputs))
            # Where a rule the round takes stands in each row: at the word that
            # last arrived (none yet, -1), or with no word left at the close,
            # of whose rounds the row has taken ``closed``. The round's own
            # number is the column the rule is written at.
            count = torch.zeros_like(self.present, dtype=torch.long)
            slots = (count - 1, count, count)
            buffer = self._open_buffer()
            B_init = len(self.present)
            if grammar[2][0] is not None:
                # Nothing is painted yet: readings of no node, and none counted.
                tree = grammar[2][0]
                none = STMChunks.held_percepts(tree, torch.zeros_like(STMChunks.held(tree)))
                buffer = buffer._replace(painted=(*none, torch.zeros_like(tree[STMChunks.DEPTH])))
            elif s.has_act:
                buffer = buffer._replace(
                    painted=empty_canvas(
                        B_init,
                        max(8, s.W),
                        attended_capacity(),
                        WHERE_WIRES,
                        device=inputs.current.device,
                        dtype=inputs.current.dtype,
                    )
                )
            self._eager_turn_int = None if capturing else 0
            bind_links = getattr(getattr(s.owner, 'mtm', None), 'bind_links', None)
            stm0 = grammar[2][0]
            if bind_links is not None and s.bind_slots > 0:
                d_pool = (int(stm0[STMChunks.BUFFER].shape[-1])
                          if stm0 is not None else int(getattr(s.owner, 'concept_dim', bind_links.width)))
                pool_carry = bind_links.initial_loop_carry(
                    B_init, width=d_pool, device=inputs.current.device, dtype=inputs.current.dtype
                )
            else:
                pool_carry = None
            s.quantize_unidentified = (pool_carry is None)
            if s.has_remember and grammar[2][0] is not None:
                stm0 = grammar[2][0]
                d_stm = int(stm0[STMChunks.BUFFER].shape[-1])
                # The sentence's clause records: a count, then for each
                # remember a copy of the tree at the root (the fields
                # ``STMChunks.clause`` gives, each ``[B, K, N, ...]``), the
                # root's slot and whether the record is in use, and last the
                # row's cover of the open field. ``K`` is fixed for the
                # compiled loop at stmCapacity, the width of the vine; ``N`` is
                # the nodes STM holds.
                rem_cap = int(STMChunks.entries(stm0))
                dev0 = inputs.current.device
                open0 = s.held[:, :int(s.owner.nVectors), :]
                def _record(field, fill=0):
                    like = stm0[field]
                    return torch.full((B_init, rem_cap, *like.shape[1:]), fill, dtype=like.dtype, device=like.device)
                rem_carry = (
                    torch.zeros((B_init,), dtype=torch.long, device=dev0),
                    _record(STMChunks.BUFFER), _record(STMChunks.CHILDREN, -1),
                    _record(STMChunks.OPERATOR, -1), _record(STMChunks.ORDERS, -1),
                    _record(STMChunks.TRUTH), _record(STMChunks.WHERE), _record(STMChunks.WHEN),
                    torch.zeros((B_init, rem_cap, stm0[STMChunks.STACK].shape[1]), dtype=torch.bool, device=dev0),
                    torch.full((B_init, rem_cap), -1, dtype=torch.long, device=dev0),
                    torch.zeros((B_init, rem_cap), dtype=torch.bool, device=dev0),
                    # The round each clause was remembered at, and the loss
                    # of the cover after it: column 0 holds ``ℓ_0`` and
                    # column ``k`` holds ``ℓ_k``, for credit by clause pairs.
                    torch.full((B_init, rem_cap), -1, dtype=torch.long, device=dev0),
                    torch.cat((cover_loss(torch.zeros_like(open0), open0)[:, None].detach(),
                               open0.new_zeros((B_init, rem_cap))), 1),
                    torch.zeros_like(open0),
                )
            else:
                rem_carry = None
            rounds = self._choose_round(walk, self._compose_rounds, inputs, grammar[2][0], slots, grammar, buffer,
                                        pool_carry=pool_carry, rem_carry=rem_carry)
            receipts = tree_map(lambda t: t.new_zeros((budget, *t.shape)), report)
            initial = (rounds, inputs, (walk.accepted, walk.descended, walk.values), grammar, receipts,
                       None if s.forecasts is None else inputs.memory.new_zeros(
                           len(self.present), len(s.forecasts.inventory_rows()), 2),
                       slots, buffer, pool_carry, rem_carry)

        if capturing:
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
                return tuple(values[i].clone(memory_format=torch.contiguous_format) for i in slots)

            def condition(*tensors):
                rounds = unpack(tensors)[0]
                # A round is run while a row remains open (including no-op turns
                # under learned legality) or takes a look, rule, push, or tree op.
                return ((self.present & ~rounds[0].closed)
                        | rounds[3] | (rounds[4] >= 0) | rounds[5] | (rounds[6] >= 0) | (rounds[8] >= 0)).any()

            def body(*tensors):
                return pack(_body_step(unpack(tensors)))

        def _write_receipt(turn, column, value):
            if (not capturing and not column.requires_grad and not value.requires_grad
                    and column.dtype == value.dtype):
                return column.index_copy_(0, turn, value[None])
            return column.index_copy(0, turn, value[None])

        def _body_step(loop_state, *, has_look=True, has_push=True, has_word_rule=True, has_close_rule=True,
                       has_tree=True, has_reverse=True, word_active_ops=None, close_active_ops=None, next_turn_int=None):
            scheduled, inputs, reading, grammar, receipts, previous_prediction, slots, buffer, pool_carry, rem_carry = loop_state
            rounds, left, kind, rows, rule, pushing, tree, step_failed, reverse, attention_units = scheduled
            state = object.__new__(SentenceReading)
            state.__dict__.update(walk.__dict__)
            state.accepted, state.descended, state.values = reading
            state.history = inputs.history.occurrences
            state.taken = state.history.turn
            turn = state.taken.reshape(1)
            # A row that pushes puts the unit its last look took on the
            # tree. It makes no look at this round.
            if has_push:
                own, buffer, grammar, receipt, pushing, word, pushed = self._enqueue(
                    state, inputs, buffer, pushing, grammar, arrive)
                inputs = inputs._replace(own=own)
                receipts = tree_map(lambda col, val: _write_receipt(turn, col, val), receipts, receipt)
            elif has_look:
                # No row pushes at this round: the arrival is not run. The
                # tree, the buffer and the bank stand, and the round's
                # receipt, read only at a round that pushed, is not written.
                pushing, word, pushed = self._no_push(state, buffer)
            if has_look:
                before_look = inputs
                _, inputs, result = self._step_round(state, rounds, inputs, grammar[2][0], (left, kind, rows),
                                                     dict(pushed, pushed=pushing, word=word),
                                                     attended=buffer.percepts, attention_units=attention_units,
                                                     in_place=not capturing)
                _, unit, fragment, percepts, activity, rows, index, look_state, prediction = result
                # A row that made no look at this round (it pushed or took a
                # rule) reads at its next look what its last look left: its
                # field, its trace and its place stand.
                def stands(name):
                    old, new = getattr(before_look, name), getattr(inputs, name)
                    if not (torch.is_tensor(old) and torch.is_tensor(new) and old.shape == new.shape):
                        return new
                    return torch.where(rows.reshape(-1, *([1] * (new.ndim - 1))), new, old)
                inputs = inputs._replace(**{name: stands(name) for name in (
                    'own', 'memory', 'observed', 'current', 'delimiter_context', 'where')})
                if prediction is not None:
                    prediction = torch.where(rows[:, None, None], prediction, previous_prediction)
                # A look replaces the row's buffer: the unit it took (none where
                # it found none or read a delimiter) and what it returned.
                held = buffer.fragment
                if held is not None and fragment is not None:
                    held = {name: torch.where(rows.reshape(-1, *([1] * (value.ndim - 1))), fragment[name].to(value), value)
                            for name, value in held.items()}
                next_buf_state = (buffer.state if look_state is None else (
                    look_state.to(buffer.state) if buffer.state is None
                    else torch.where(rows[:, None], look_state.to(buffer.state), buffer.state)))
                buffer = AttendBuffer(torch.where(rows, torch.where(unit, index, -1), buffer.unit),
                                    torch.where(rows[:, None], percepts, buffer.percepts),
                                    torch.where(rows[:, None], activity.to(buffer.activity), buffer.activity), held,
                                    buffer.painted, next_buf_state)
                if grammar[2][0] is not None:
                    stm_l = STMChunks.tick_decay(grammar[2][0], rows, decay=0.125)
                    grammar = (*grammar[:2], (stm_l, *grammar[2][1:]), *grammar[3:])
            else:
                B_rows = len(rows)
                history = inputs.history
                neg_one = history.occurrences.actions.new_full((B_rows,), -1)
                no_alt = torch.zeros_like(rows)
                zero_prob = history.occurrences.probabilities.new_zeros(B_rows)
                occurrences = history.occurrences.append(neg_one, no_alt, zero_prob, zero_prob)
                decisions = history.decisions
                if has_push:
                    push_record = dict(pushed, pushed=pushing, word=word)
                    written = STMAttendHistory._write(
                        decisions, push_record, turn, state.history.actions.shape[1],
                        in_place=not capturing)
                    decisions = {**decisions, **written}
                inputs = inputs._replace(history=history._replace(occurrences=occurrences, decisions=decisions))
                state.history = occurrences
                state.taken = state.taken + 1
                prediction = previous_prediction
            # A word that arrived is the row's current word.
            word_at, closed, failed_ops = slots
            failed_ops = failed_ops + step_failed.long()
            if has_push:
                word_at = torch.where(pushing, word, word_at)
            if has_tree:
                names = self.model.languageSpace.TREE_OPERATORS
                if buffer.painted is not None and (not capturing or 'act' in enabled_tree):
                    acting = tree == names.index('act')
                    if acting_any := (capturing or bool(acting.any())):
                        buffer = buffer._replace(
                            painted=self._act(inputs, acting, buffer.painted, buffer=buffer, pool_tail=_pool_tail_of(pool_carry))
                        )
                stm, lang, feedback = grammar[2]
                if stm is not None:
                    rooted = STMChunks.root(stm) >= 0
                    # ``apply`` uses and pops the STM root; ``dequeue`` transfers the head concept back to cognition.
                    leaving = rooted & ((tree == names.index('apply')) | (tree == names.index('dequeue')))
                    for name in self.model.languageSpace.FIELD_OPERATORS:
                        if capturing and name not in enabled_tree:
                            continue
                        selected = tree == names.index(name)
                        if capturing or bool(selected.any()):
                            inputs, buffer = self._field_step(name, selected, stm, inputs, buffer)
                            if name == 'cognize':
                                stm = STMChunks.tick_decay(stm, selected, decay=0.125)
                    if not capturing or {'apply', 'dequeue'} & enabled_tree:
                        applying = (tree == names.index('apply')) & rooted
                        dequeuing = (tree == names.index('dequeue')) & rooted
                        activating = applying | dequeuing
                        if capturing or bool(activating.any()):
                            root_slot = STMChunks.root(stm).clamp_min(0)
                            root_row = STMChunks.parse_read(stm[STMChunks.ROWS], root_slot)
                            root_vec = STMChunks.parse_read(stm[STMChunks.BUFFER], root_slot)
                            root_order = STMChunks.parse_read(stm[STMChunks.ORDERS], root_slot)
                            root_truth = STMChunks.parse_read(stm[STMChunks.TRUTH], root_slot)
                            root_act = STMChunks.parse_read(stm[STMChunks.ACTIVATIONS], root_slot)
                            root_named = STMChunks.parse_read(stm[STMChunks.NAMED], root_slot)
                            root_left = STMChunks.parse_read(stm[STMChunks.CHILDREN], root_slot)[..., 0]
                            presence = torch.stack((root_act, torch.zeros_like(root_act)), dim=-1)
                            fallback_ev = root_truth.new_tensor((1.0, 0.0)).expand_as(root_truth)
                            deq_ev = torch.where(
                                root_truth.abs().sum(-1, keepdim=True) > 0,
                                root_truth,
                                torch.where(root_act.unsqueeze(-1) > 0, presence, fallback_ev),
                            ).to(inputs.current)
                            V_cur = inputs.current.shape[1]
                            known_base = (root_row >= 0) & (root_row < V_cur) & ((root_named > 0) | (root_left < 0))
                            direct_gate = dequeuing & known_base
                            v_idx = torch.arange(V_cur, device=inputs.current.device)[None, :, None]
                            sym_mask = direct_gate[:, None, None] & (
                                v_idx == root_row.clamp(0, max(0, V_cur - 1))[:, None, None]
                            )
                            next_symbols = torch.where(
                                sym_mask, torch.maximum(inputs.current, deq_ev[:, None, :]), inputs.current
                            )
                            inputs = inputs.with_cognitive(inputs.cognitive_state().with_symbols(next_symbols))
                            novel_gate = activating & ~known_base
                            if isinstance(pool_carry, tuple):
                                from TemporaryPools import BindSymbolLinks
                                pool_carry = BindSymbolLinks.allocate_in_carry(
                                    pool_carry, novel_gate,
                                    intension=root_vec, order=root_order, evidence=deq_ev,
                                )
                            else:
                                composed_deq = dequeuing & ~known_base
                                if capturing or bool(composed_deq.any()):
                                    inputs, buffer = self._field_step('apply', composed_deq, stm, inputs, buffer)
                    if not capturing or {'apply', 'dequeue'} & enabled_tree:
                        stm = STMChunks.dequeue(stm, leaving)
                    if rem_carry is not None and (not capturing or 'remember' in enabled_tree):
                        rem_count, *rem_tree, rem_held, rem_root, rem_valid, rem_round, rem_loss, rem_cover = rem_carry
                        # remember requires a closed root that it has not
                        # recorded as it stands, and room in the records.
                        # Otherwise it does nothing, and is charged as any
                        # operator whose precondition fails.
                        rem_cap = rem_valid.shape[1]
                        chose_remember = tree == names.index('remember')
                        remembering = (chose_remember & STMChunks.closed(stm) & ~STMChunks.remembered(stm)
                                       & (rem_count < rem_cap))
                        remember_failed = chose_remember & ~remembering
                        if capturing or bool(remembering.any()):
                            clause = STMChunks.clause(stm)
                            root_vec = STMChunks.parse_read(stm[STMChunks.BUFFER], clause['root'].clamp_min(0))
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
                            rem_tree = [_keep(old, clause[name]) for old, name in zip(
                                rem_tree, ('nodes', 'children', 'operator', 'orders', 'truth', 'where', 'when'))]
                            rem_held = _keep(rem_held, clause['held'])
                            rem_root = _keep(rem_root, clause['root'])
                            rem_valid = rem_valid | slot_mask
                            # ``rounds`` stands after this round's choice.
                            rem_round = torch.where(slot_mask, (rounds.turn - 1).reshape(-1)[:1], rem_round)
                            after = F.pad(slot_mask, (1, 0))
                            rem_loss = torch.where(after, joined['loss'].detach()[:, None].to(rem_loss), rem_loss)
                            rem_count = rem_count + remembering.long()
                            # STM keeps the clause: only the root's flag is set,
                            # so later clauses of the WFF can share its parts.
                            stm = STMChunks.mark_remembered(stm, remembering)
                            rem_carry = (rem_count, *rem_tree, rem_held, rem_root, rem_valid, rem_round, rem_loss, rem_cover)
                        failed_ops = failed_ops + remember_failed.long()
                    grammar = (*grammar[:2], (stm, lang, feedback), *grammar[3:])
            if has_reverse and getattr(self.model, 'round_reverse_rules', False):
                stm, lang, feedback = grammar[2]
                splitting = (reverse >= 0) & (STMChunks.root(stm) >= 0)
                if capturing or bool(splitting.any()):
                    stm = split_entry(self.model.languageSpace, stm, splitting, reverse)
                grammar = (*grammar[:2], (stm, lang, feedback), *grammar[3:])
            if has_word_rule or has_close_rule:
                # A row that took a rule runs one round of the grammar, written
                # at this round's column: at its current word while a word is
                # left, else at the close. It made no look, so what is left to
                # it stands as it did when the rule was offered.
                took = rule >= 0
                closing = took & ~(s.live & ~state.accepted).any(-1)
                chooser = state.chooser
                binary = rule < chooser.r_reduce
                only_rule = (torch.where(took, torch.where(binary, 1, 2), 0),
                             torch.where(took, torch.where(binary, rule, rule - chooser.r_reduce), 0))
                # ``rounds`` stands after this round's choice.
                column = (rounds.turn - 1).expand(len(took))
                prev_order = (grammar[2][1][28]
                              if grammar[2][1] is not None and len(grammar[2][1]) > 28 else None)
                self._round_branch_hint = (None if capturing else
                                           (has_word_rule, has_close_rule, word_active_ops, close_active_ops))
                try:
                    advanced = take_round(only_rule, took, closing, word_at, column,
                                          (state.limit - column).expand(len(took)), *grammar)
                finally:
                    if not capturing:
                        self._round_branch_hint = None
                if capturing:
                    active = took.any()
                    grammar = tree_map(lambda old, new: torch.where(active, new, old)
                                       if torch.is_tensor(old) else old, grammar, advanced)
                else:
                    grammar = advanced
                if prev_order is not None:
                    next_order = grammar[2][1][28]
                    rule_applied = took & (next_order.gather(1, column[:, None])[:, 0]
                                           != prev_order.gather(1, column[:, None])[:, 0])
                    failed_ops = failed_ops + (took & ~rule_applied).long()
                slots = (word_at, closed + closing.long(), failed_ops)
            else:
                slots = (word_at, closed, failed_ops)
            if save_prefix:
                ckpt_turn = len(prefix_checkpoints)
                ckpt_grammar = grammar
                if len(grammar) == 8:
                    ckpt_grammar = (*grammar[:6], (grammar[6][0].clone(), grammar[6][1].clone()), grammar[7])
                round_log_snap = (None if (getattr(self, '_round_log_ref', None) is None
                                           or self._round_log_ref[0] is None)
                                  else self._round_log_ref[0].clone())
                obs_grads = {name: col[:ckpt_turn] for name, col in inputs.history.observations.items()
                             if col.requires_grad}
                rec_grads = tree_map(
                    lambda col: col[:ckpt_turn] if torch.is_tensor(col) and col.requires_grad else None,
                    receipts,
                )
                prefix_checkpoints.append((
                    rounds,
                    inputs[:-1],
                    inputs.history.errors.clone(),
                    inputs.history.active.clone(),
                    inputs.history.occurrences,
                    (state.accepted, state.descended, state.values),
                    ckpt_grammar,
                    prediction,
                    slots,
                    buffer,
                    round_log_snap,
                    obs_grads,
                    rec_grads,
                    pool_carry,
                    rem_carry,
                ))
            self._eager_turn_int = next_turn_int
            scheduled = self._choose_round(state, rounds, inputs, grammar[2][0], slots, grammar, buffer,
                                           pool_carry=pool_carry, rem_carry=rem_carry)
            return (scheduled, inputs, (state.accepted, state.descended, state.values), grammar, receipts,
                    prediction, slots, buffer, pool_carry, rem_carry)

        rounds_run = start_round
        try:
            if capturing:
                result = _carries_with_grad(pack(initial))
                if getattr(self, '_hop_safe', True):
                    result = torch.while_loop(condition, body, result)
                else:
                    # Non-canonical perception mutates Space carriers in place, which
                    # torch.while_loop forbids as an external HOP side effect; unroll
                    # over the static budget while staying inside one fullgraph capture.
                    for _ in range(budget):
                        active = condition(*result)
                        stepped = body(*result)
                        result = tuple(torch.where(active, new, old) for old, new in zip(result, stepped))
                loop_out = unpack(result)
            else:
                # Eager runs the same body round after round; skip pytree pack/unpack
                # on every iteration while keeping identical loop state tuples.
                r_reduce = int(walk.chooser.r_reduce)
                loop_out = initial
                while True:
                    scheduled, _, reading, _, _, _, _, _, _, _ = loop_out
                    rows_r, rule_r, push_r, tree_r, rev_r = (
                        scheduled[3], scheduled[4], scheduled[5], scheduled[6], scheduled[8])
                    took = rule_r >= 0
                    closing = took & ~(s.live & ~reading[0]).any(-1)
                    word_rule_mask = took & ~closing
                    close_rule_mask = took & closing
                    flags = torch.cat((
                        (self.present & ~scheduled[0].closed).any().long().reshape(1),
                        rows_r.any().long().reshape(1),
                        push_r.any().long().reshape(1),
                        word_rule_mask.any().long().reshape(1),
                        close_rule_mask.any().long().reshape(1),
                        (tree_r >= 0).any().long().reshape(1),
                        (rev_r >= 0).any().long().reshape(1),
                        torch.where(word_rule_mask, rule_r, -1),
                        torch.where(close_rule_mask, rule_r, -1),
                    )).tolist()
                    still_open, has_look, has_push, has_word_rule, has_close_rule, has_tree, has_reverse = (
                        bool(flags[0]), bool(flags[1]), bool(flags[2]), bool(flags[3]), bool(flags[4]), bool(flags[5]),
                        bool(flags[6]))
                    if not (still_open or has_look or has_push or has_word_rule or has_close_rule or has_tree or has_reverse):
                        break
                    B_loop = len(rule_r)
                    word_rules = flags[7:7 + B_loop]
                    close_rules = flags[7 + B_loop:7 + 2 * B_loop]
                    word_active_ops = ((frozenset(r for r in word_rules if 0 <= r < r_reduce),
                                        frozenset(r - r_reduce for r in word_rules if r >= r_reduce))
                                       if has_word_rule else None)
                    close_active_ops = ((frozenset(r for r in close_rules if 0 <= r < r_reduce),
                                         frozenset(r - r_reduce for r in close_rules if r >= r_reduce))
                                        if has_close_rule else None)
                    loop_out = _body_step(loop_out, has_look=has_look, has_push=has_push,
                                          has_word_rule=has_word_rule, has_close_rule=has_close_rule,
                                          has_tree=has_tree, has_reverse=has_reverse,
                                          word_active_ops=word_active_ops, close_active_ops=close_active_ops,
                                          next_turn_int=rounds_run + 1)
                    rounds_run += 1
        finally:
            self._eager_round_meta = None
            self._eager_turn_int = None
        scheduled, self._look_inputs, reading, grammar, receipts, prediction, final_slots, buffer, final_pool_carry, final_rem_carry = loop_out
        # The row is charged the loss of its whole WFF once: ``ℓ_K``, and
        # ``ℓ_0`` (the cover is zero) where nothing was remembered.
        self._remember_records = (None if final_rem_carry is None else (
            *final_rem_carry, cover_loss(final_rem_carry[-1], s.held[:, :int(s.owner.nVectors), :])))
        self._final_pool_tail = _pool_tail_of(final_pool_carry)
        if not torch.compiler.is_compiling() and isinstance(final_pool_carry, tuple):
            mtm_bl = getattr(getattr(s.owner, 'mtm', None), 'bind_links', None)
            if mtm_bl is not None:
                mtm_bl.sync_from_carry(final_pool_carry)
        if save_prefix:
            self._prefix_checkpoints = prefix_checkpoints
            self._final_receipts = receipts
        self._compose_rounds = scheduled[0]
        self._failed_ops = final_slots[2]
        self._painted = buffer.painted
        self._motor_output = self.model.languageSpace.motor_output_enabled()
        walk.accepted, walk.descended, walk.values = reading
        walk.history = self._look_inputs.history.occurrences
        # A captured forward exports fixed-width columns. The activity flags
        # distinguish the executed turns; the recurrence itself stops at done.
        capturing = torch.compiler.is_compiling()
        pushed_all = self._look_inputs.history.decisions['pushed']
        if capturing:
            walk.taken = budget
            self._round_count = budget + 1
            self._decision_count = self._field_count = walk.taken
            if not walk.taken:
                return
            pushed = pushed_all[:walk.taken]
            turns = range(budget)
        else:
            active_all = self._look_inputs.history.observations['active'].any(-1)
            meta = torch.cat((
                walk.history.turn.reshape(1).long(),
                pushed_all.any(-1).long(),
                active_all.long(),
            )).tolist()
            walk.taken = int(meta[0])
            self._round_count = rounds_run + 1
            self._decision_count = self._field_count = walk.taken
            if not walk.taken:
                return
            pushed = pushed_all[:walk.taken]
            turns = [i for i, v in enumerate(meta[1:1 + walk.taken]) if v]
            look_active = meta[1 + budget:1 + budget + walk.taken]
        # The rounds have ended: the tree is computed (``interpret``, left
        # uncompiled in the loop, and each node over it).
        stm, lang, feedback = grammar[2]
        if stm is not None and not capturing:
            from TreeEvaluation import compiled
            grammar = (*grammar[:2], (compiled(self.model.languageSpace, stm), lang, feedback), *grammar[3:])
        close_state(grammar)
        if prediction is not None:
            from ConceptSpread import write_look
            rows = s.forecasts.inventory_rows()
            looked = self._look_inputs.history.observations['active'].any(0)
            write_look(s.owner, rows, prediction, active=looked)
        columns = self._look_inputs.history.observations
        if self.model.training and s.forecasts is not None:
            stages = getattr(s.owner, '_expectation_stages', None) or {}
            active_turns = columns['active'].any(-1)
            has_active = active_turns.any()
            idx = torch.arange(active_turns.shape[0], device=active_turns.device)
            last = torch.where(active_turns, idx, -1).amax().clamp_min(0).reshape(1)
            # The stages are measures, recorded detached at each look; the
            # loop's carry (``_carries_with_grad``) gives the column a graph,
            # which the measure kept past the sentence must not hold.
            s.owner._expectation_stages = dict(stages, **{name: torch.where(has_active,
                columns[name].index_select(0, last)[0], stages.get(name, columns[name].new_zeros(()))).detach()
                for name in ('concepts', 'symbols', 'percepts')})
        if self.look_credit is not None and 'scored' in columns:
            self.look_credit.terms.extend(zip(*(columns[name][:walk.taken].unbind()
                                               for name in ('error', 'mass', 'scored')), strict=True))
        for turn in turns:
            record(turn + 1, pushed[turn], tree_map(lambda col: col[turn], receipts))

    def clause_credit(self, round_cost):
        """Credit by clause pairs. The WFF before a clause and the WFF after
        it differ by the choices of the rounds between the two calls of
        ``remember``, so every round of segment ``k`` is given

            ``ΔC_k = (ℓ_k − ℓ_{k−1}) + round_cost × the rounds of segment k``

        with the first clause compared against the empty WFF. Returns the
        difference ``[B, R]`` and the rounds it applies to ``[B, R]``: those
        up to the row's last ``remember`` where more than one operator could
        be taken. The rounds after the last clause have no pair inside the
        row. ``None`` where the loop kept no clause records."""
        records = getattr(self, '_remember_records', None)
        if records is None or self._compose_rounds is None or not self._round_count:
            return None
        valid, at, loss = records[REM_VALID], records[REM_ROUND], records[REM_LOSS]
        R = self._round_count
        turn = torch.arange(R, device=at.device)[None, :, None]              # [1, R, 1]
        # The clause each round leads to: the count of clauses remembered
        # before it.
        segment = (valid[:, None, :] & (at[:, None, :] < turn)).sum(-1)      # [B, R]
        inside = segment < valid.sum(-1, keepdim=True)
        k = segment.clamp_max(valid.shape[1] - 1)
        end = at.gather(1, k)
        start = torch.where(k > 0, at.gather(1, (k - 1).clamp_min(0)), -1)
        gain = loss.gather(1, k + 1) - loss.gather(1, k)
        difference = gain + float(round_cost) * (end - start).to(gain)
        return difference.detach(), inside & self.round_column('eligible')

    def round_column(self, name):
        """The chosen rounds as [stream, round, ...], in the layout used for credit."""
        return getattr(self._compose_rounds.history, name)[:self._round_count].transpose(0, 1)

    @property
    def rounds(self):
        """The recorded operators in path order, including the closing choice."""
        return tuple(self._compose_rounds.history.choice(i) for i in range(self._round_count))

    def operators(self):
        """What the cost of the path reads of its compose loop
        (``WholePaths.operator_count``, ``WholePaths.not_trying``): the
        rounds each row took before its ``done`` ``[B]``, whatever each took
        (a look, one that found nothing among them, a ``enqueue``, or a rule, one that
        applied nothing among them: a chooser that can take an operator
        that fails must see its charge; Alec, 2026-12-05);
        the ``done`` that ended each row ``[B]``, one in every row of the
        sentence, chosen or forced at its last action (a row that pays for
        ``done`` only where it chose it would find it cheaper not to; Alec,
        2026-12-04); the probability the first round put on ``done`` ``[B]``, with
        its gradient on the compose chooser's scores; zero where ``done``
        was not chosen against another operator there; and the length of
        the row's one output: the readings ``act`` painted, of all the
        columns it can paint. A row that never acted has a length of zero,
        whatever its tree holds. None where the loop took no round."""
        if self._compose_rounds is None:
            return None
        history = self._compose_rounds.history
        rounds = ((history.action >= 0) & (history.action != 1)).sum(0)
        dones = ((history.action == 1).any(0) & self.present).long()
        first = history.logits[0].softmax(-1)[:, 1]
        answer = (None if self._painted is None else
                  (self._painted[3], int(self._painted[0].shape[1])))
        return LoopOperators(rounds, dones, torch.where(history.eligible[0], first, 0.),
                             failed=getattr(self, '_failed_ops', None), answer=answer)

    def _round_options(self, turn, *, turn_int=None):
        """What this round's choice replays of the path it departs from
        (``self.prior``): every round up to the departure, the round of a departure at this
        round masked (the other operator taken)."""
        if self.prior is None or self.prior._compose_rounds is None:
            return {}
        compiling = torch.compiler.is_compiling()
        if turn_int is None and not compiling:
            turn_int = getattr(self, '_eager_turn_int', None)
        meta = None if (compiling or turn_int is None) else getattr(self, '_eager_round_meta', None)
        if meta is not None:
            prior_rounds, close_dep_turns, max_replay_turn = meta
            if turn_int >= prior_rounds:
                return {}
            need_replay = turn_int <= max_replay_turn
            need_mask = turn_int in close_dep_turns
            if not need_replay and not need_mask:
                return {}
            prior = self.prior._compose_rounds
            actions = prior.history.action
            slot = turn.clamp_max(actions.shape[0] - 1).reshape(1)
            old = torch.where(turn < prior.turn, actions.index_select(0, slot)[0], -1)
            opts = {}
            if need_replay:
                at_attention = self.draw['attention_round']
                at_close = self.draw.get('close_round')
                replay = (at_attention < 0) | (turn <= at_attention)
                if at_close is not None:
                    replay = replay & ((at_close < 0) | (turn < at_close))
                opts['replay_action'] = torch.where(replay, old, -1)
            if need_mask:
                opts['masked_action'] = torch.where(self.draw['close_round'] == turn, old, -1)
            return opts
        if not compiling and self._round_count >= self.prior._round_count:
            return {}
        prior = self.prior._compose_rounds
        actions = prior.history.action
        slot = turn.clamp_max(actions.shape[0] - 1).reshape(1)
        old = torch.where(turn < prior.turn, actions.index_select(0, slot)[0], -1)
        none = torch.full_like(old, -1)
        at_attention = self.draw['attention_round']
        at_close = self.draw.get('close_round', none)
        # The round that takes the departing look is replayed: its attend
        # makes that look.
        replay = (((at_attention < 0) | (turn <= at_attention))
                  & ((at_close < 0) | (turn < at_close)))
        return dict(replay_action=torch.where(replay, old, -1),
                    masked_action=torch.where(at_close == turn, old, -1))

    def begin(self, stack=None):
        """Open the path's looks: the opening's wide look, its forecasts and
        growth, and the state each look reads and carries to the next, kept
        at ``self._walk_state`` (None where the sentence has no bank, and
        there is nothing to look at)."""
        model, state = self.model, self.walk
        self._walk_state = None
        self._compose_rounds, self._look_inputs, self._round_count, self._failed_ops = None, None, 0, None
        self._node_rows_cache = None
        self._eager_round_meta = None
        self._eager_turn_int = None
        self._lit_symbols_cache = None
        owner = model._concept_owner()
        opened = model._sentence_open_fields[self.sid]
        bank = model.perceptualSpace.set_sentence_bank(model.perceptualSpace.sentence_bank(self.sid))
        concepts = model._attention_word_concepts[:, :state.known.shape[1]]
        B, W = state.known.shape
        live = (state.spans[..., 1] > state.spans[..., 0]) & self.present[:, None]
        from LookForecast import LookForecast
        # All departures start at this sentence's same wide-open observation.
        if opened is not None:
            self.open_forecast = (self.prior.open_forecast if self.prior is not None
                                  else LookForecast(owner, opened, state.spans))
        forecasts = self.open_forecast
        own = bank.activity.clone() if bank is not None else None
        observation = model.conceptualSpace.stm.model_state
        observation.begin_looks(state.spans, self.present, state.history)
        observation.opening_concept_cost = (
            forecasts.opening_omission_cost(live) if (model.training and forecasts is not None) else None)
        field, rows = opened, self.present
        extent = live
        surprise = forecasts.latest if forecasts is not None else None
        self.opening_growth = None
        self._opening = dict(field=field, extent=extent, active=rows, surprise=surprise)
        self._field_count = self._decision_count = 0
        if bank is None:
            return
        from RequestRead import prepare_place_axes
        prepare_place_axes(bank)
        from Attention import ComposeRounds
        # A round of the one loop chooses among attend, done, each fragment,
        # where the loop applies them the compose rules, push, and the
        # tree's operators.
        self._compose_rounds = ComposeRounds.empty(
            state.keys, state.history.actions.shape[1],
            2 + len(state.chooser.fragment_kinds) + self._rule_columns(state.chooser)
            + int(getattr(state.chooser, '_push_menu_column', own.new_zeros(0)).numel())
            + int(getattr(state.chooser, '_tree_menu_columns', own.new_zeros(0)).numel())
            + (int(getattr(state.chooser, '_reverse_menu_columns', own.new_zeros(0)).numel())
               if getattr(self.model, 'round_reverse_rules', False) else 0))
        # A record that nothing reads (§19.125): each reading's .where
        # wires and code on the .what columns, at its bracket in the bank.
        from Places import readings
        if self.prior is None:
            found_where, _, found_code = readings(bank)
            self.observed_readings = found_where.detach(), found_code.detach()
        else:
            self.observed_readings = self.prior.observed_readings
        found_where, found_code = self.observed_readings
        V = int(owner.nVectors)
        compiling = torch.compiler.is_compiling()
        regions = None if compiling else getattr(model, '_compiled_sentence_regions', None)
        lang = getattr(model, 'languageSpace', None)
        has_field_ops = True if compiling else (
            lang is not None and hasattr(lang, 'enabled_tree_operators')
            and any(name in lang.FIELD_OPERATORS for name in lang.enabled_tree_operators())
        )
        att_proj = getattr(state.chooser, 'attention_proj', None)
        attention_proj_active = (att_proj is not None and bool(att_proj.weight.any()))
        has_remember = (
            lang is not None and hasattr(lang, 'enabled_tree_operators')
            and 'remember' in lang.enabled_tree_operators()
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
        memory = torch.zeros_like(held)
        primed = self._opening_primed(model, owner, B, held) if owner.percept_delay else None
        if primed is not None:
            # The opening is look zero: the first look reads its trace.
            memory = primed[1]
        if self.supplied is None:
            from LookForecast import OccurrenceCredit
            self.look_credit = (self.prior.look_credit.fork() if self.prior is not None and self.prior.look_credit is not None
                                else OccurrenceCredit(owner, bank, choose_extent=False))
        reg = getattr(bank, 'registry', None)
        ranges = getattr(reg, '_ranges', None)
        if reg is not None and ranges is not None and 'text' in ranges:
            t0, t1 = ranges['text']
            motor_text_grid = reg.grid[t0:t1].detach().to(device=own.device, dtype=own.dtype)
        else:
            motor_text_grid = None
        cb = getattr(owner, 'similarity_codebook', None)
        codebook_w = (cb.W[:int(owner.nVectors)].detach()
                      if cb is not None and getattr(cb, 'W', None) is not None else None)
        mtm_store = getattr(owner, 'mtm', None)
        bind_links = getattr(mtm_store, 'bind_links', None)
        bind_slots = int(bind_links.bind_slots) if bind_links is not None else 0
        present_any = bool(self.present.any())
        self._attention_units_cache = None
        from types import SimpleNamespace
        self._walk_state = SimpleNamespace(
            owner=owner, bank=bank, concepts=concepts, W=W, live=live, supplied_order=self._supplied_order(state),
            forecasts=forecasts, observation=observation,
            found_where=found_where, found_code=found_code,
            read=model.request_read, attention_network=getattr(model, 'attention_network', None),
            motor_network=getattr(model, 'motor_network', None),
            motor_text_grid=motor_text_grid,
            held=held,
            attention_proj_active=attention_proj_active,
            has_remember=has_remember,
            has_act=has_act,
            codebook_w=codebook_w,
            bind_slots=bind_slots,
            present_any=present_any,
            stream=torch.arange(B, device=own.device),
            word_slots=torch.arange(W, device=own.device)[None],
            compiling=compiling, regions=regions, has_field_ops=has_field_ops,
            narrow_fn=regions['narrow'] if regions else narrow,
            look_fn=regions.get('look_and_spread') if regions else None,
            # Whether a fragment runs, read once for the path: where none
            # does, a look makes no read for one.
            fragments=state.chooser.fragments_running())
        # Look zero is the open look: attend with attention fully open
        # (:meth:`_seen`). It takes no unit, consults no chooser and takes
        # no round; what it returned is the loop's first buffer.
        if self.prior is not None and getattr(self.prior, 'open_look', None) is not None:
            percepts, kept, where, open_reading = self.prior.open_look
            owner._open_read()
            publish_look(owner, open_reading)
            self.open_look = self.prior.open_look
        else:
            request = attend(model, self.present, open=True)
            _, looked, lit, open_reading = mapped_look(model, bank, request, own, open=True)
            owner._open_read()
            publish_look(owner, open_reading)
            percepts, kept, where = self._seen(observation, bank, lit, looked, observation.last_where)
            self.open_look = (percepts, kept, where, open_reading)
        observation.last_where = where
        self._look_inputs = LookInputs(own, memory, None if primed is None else primed[0], held,
                                       own.new_zeros(B, state.chooser.d_model), where,
                                       None if forecasts is None else forecasts.observations, self.opening_before,
                                       observation.look_history)
        init_tail = (bind_links.tail_activations(B, device=own.device, dtype=own.dtype)
                     if bind_links is not None and bind_slots > 0 else None)
        observation.set_cognitive_state(self._look_inputs.cognitive_state(
            held, tail_seats=init_tail,
            bind_slots=(bind_slots if init_tail is not None else 0),
        ))
        # The percepts the last sentence's pushes kept in STM go: they are
        # of another bank.
        if self._forget is not None:
            self._forget(self.present)

    def _step_round(self, state, rounds, inputs, held_stack, scheduled, pushed, *, attended=None,
                    attention_units=None, in_place=False):
        turn = inputs.history.occurrences.turn
        rounds, inputs, result = self._read_round(
            state, rounds, inputs, held_stack, scheduled, pushed, attended=attended, attention_units=attention_units)
        entry, choice, costs, *arrival = result
        history = inputs.history.record(turn, state.history.actions.shape[1], entry['field'],
            entry['extent'], entry['active'], entry['surprise'], choice, costs,
            measurements=entry.get('measurements'), in_place=in_place)
        return rounds, inputs._replace(history=history), (choice, *arrival, entry['prediction'])

    def _rule_columns(self, chooser):
        """How many compose rules a round of this path's loop chooses among:
        every one the language space holds."""
        language = getattr(self.model, 'languageSpace', None)
        if getattr(language, '_compose_binary_availability', None) is None:
            return 0
        return int(chooser.r_reduce + chooser.r_apply)

    def _offered_rules(self, language, held_stack, words_left, open_rows, slots, grammar, rounds_turn, limit):
        """The compose rules offered to each row at a round, ``[B, C]`` bool,
        the binary rules and then the unary ones, and where ``done`` can be
        taken beside them, ``[B]`` bool. The rules: those on the row's menu
        (:meth:`LanguageSpace.needs`: the flag up, the need met by the row's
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

    def _choose_round(self, state, rounds, inputs, held_stack, slots, grammar, buffer,
                      pool_carry=None, rem_carry=None):
        """One round's choice: a look, ``done``, one of the compose rules
        offered at ``slots`` (each row's current word and closing rounds
        taken, carried by :meth:`_run_compose_loop`), or ``enqueue`` where the
        row's buffer holds a unit, ``pending`` ``[B]`` (``-1`` none), and
        the tree has room for its leaf."""
        from RequestRead import lit_symbols
        s = self._walk_state
        open_rows = self.present & ~rounds.closed & (state.limit > rounds.turn)
        words_left = (s.live & ~state.accepted).any(-1)
        left = open_rows & words_left
        chooser = state.chooser
        # Each operator's own read of the tree in prefix order (TreeRead).
        prefix = None
        language = getattr(self.model, 'languageSpace', None)
        if held_stack is not None and language is not None and getattr(chooser, '_menu_seats', None) is not None:
            from TreeRead import node_rows
            if torch.compiler.is_compiling():
                prefix = node_rows(language, held_stack)
            else:
                val_args = getattr(getattr(language, 'parts_of_speech', None), '_value_arguments', None)
                key = (
                    id(language),
                    id(held_stack[0]), held_stack[0]._version,
                    id(held_stack[STMChunks.CHILDREN]), held_stack[STMChunks.CHILDREN]._version,
                    id(held_stack[STMChunks.OPERATOR]), held_stack[STMChunks.OPERATOR]._version,
                    id(held_stack[STMChunks.STACK]), held_stack[STMChunks.STACK]._version,
                    id(held_stack[STMChunks.DEPTH]), held_stack[STMChunks.DEPTH]._version,
                    id(val_args), None if val_args is None else getattr(val_args, '_version', None),
                )
                cached = self._node_rows_cache
                if cached is not None and cached[0] == key:
                    prefix = cached[3]
                else:
                    prefix = node_rows(language, held_stack)
                    self._node_rows_cache = (key, held_stack, val_args, prefix)
        learned = bool(getattr(language, 'learned_legality', False))
        has_room = STMChunks.room(held_stack) if held_stack is not None else torch.ones_like(open_rows)
        can_evict = (held_stack[STMChunks.DEPTH] > 0) if held_stack is not None else torch.zeros_like(open_rows)
        push_open = open_rows & (buffer.unit >= 0) & (has_room | can_evict)
        # ``apply``, ``dequeue``, and ``remember`` require a root; ``act`` reads live
        # cognition and paints a brush stroke while the MotorCortex canvas has room.
        tree_open = None
        rooted = (open_rows & (STMChunks.root(held_stack) >= 0)
                  if held_stack is not None else torch.zeros_like(open_rows))
        has_motor_room = (
            (open_rows & (buffer.painted[3] < buffer.painted[0].shape[1]))
            if buffer.painted is not None else open_rows
        )
        if held_stack is not None and language is not None and chooser._tree_menu_columns.numel():
            runs = language.tree_runs()
            ready = dict(
                dequeue=rooted,
                apply=rooted,
                act=has_motor_room,
                conceptualize=(buffer.percepts >= 0).any(-1),
                remember=((rooted & STMChunks.closed(held_stack) & ~STMChunks.remembered(held_stack)
                           & (rem_carry[0] < rem_carry[REM_VALID].shape[1]))
                          if rem_carry is not None else torch.zeros_like(rooted)),
            )
            tree_open = torch.stack([ready.get(name, open_rows) for name in language.TREE_OPERATORS], -1)
            tree_open = tree_open & open_rows[:, None] & runs.to(rooted.device)[None]
        reverse_open = None
        if (held_stack is not None and language is not None
                and getattr(self.model, 'round_reverse_rules', False)
                and getattr(chooser, '_reverse_menu_columns', None) is not None
                and chooser._reverse_menu_columns.numel()):
            rev_avail = torch.cat((
                language.available_rules('generate_binary'),
                language.available_rules('generate_unary'),
            )).to(rooted.device)
            reverse_open = rooted[:, None] & has_room[:, None] & open_rows[:, None] & rev_avail[None]
        rules = done_open = loop_context = rule_exec = None
        if learned:
            if held_stack is not None:
                depth = held_stack[STMChunks.DEPTH]
                cap = max(1, int(STMChunks.entries(held_stack)))
                norm_depth = depth.to(torch.float32) / float(cap)
                depth_two = (depth >= 2).to(torch.float32)
            else:
                depth = None
                norm_depth = words_left.new_zeros(len(open_rows), dtype=torch.float32)
                depth_two = norm_depth
            loop_context = torch.stack((
                words_left.to(torch.float32),
                (buffer.unit >= 0).to(torch.float32),
                has_room.to(torch.float32),
                norm_depth,
                depth_two,
                rooted.to(torch.float32),
            ), dim=-1)
            if self._rule_columns(chooser):
                rules = self._static_rule_availability(language, left.device)[None].expand(len(open_rows), -1)
                done_open = ~words_left
                if depth is not None:
                    word_at, closed, *_ = slots
                    free = torch.where(
                        words_left, word_at >= 0,
                        closed < self._closing_cap if self._closing_cap > 0 else torch.ones_like(words_left))
                    needs_pair_cache = chooser.__dict__.get('_learned_needs_pair_cache')
                    if needs_pair_cache is None or needs_pair_cache[0] != left.device:
                        pair_flags = [not is_bind for is_bind in chooser.bind_rules] + [False] * chooser.r_apply
                        needs_pair = torch.tensor(pair_flags, dtype=torch.bool, device=left.device)
                        chooser.__dict__['_learned_needs_pair_cache'] = (left.device, needs_pair)
                    else:
                        needs_pair = needs_pair_cache[1]
                    executable = torch.where(needs_pair[None], (depth >= 2)[:, None], (depth >= 1)[:, None])
                    swaps = torch.cat((chooser._pair_rewrite_rules, needs_pair.new_zeros(chooser.r_apply)))
                    executable = torch.where(swaps[None], STMChunks.binary_roots(held_stack).any(-1)[:, None], executable)
                    rule_exec = free[:, None] & executable
        elif self._rule_columns(chooser):
            rules, done_open = self._offered_rules(language, held_stack, words_left, open_rows, slots, grammar,
                                                   rounds.turn, state.limit)
        if torch.compiler.is_compiling():
            lit = lit_symbols(s.owner, inputs.current)
        else:
            cb = getattr(s.owner, 'similarity_codebook', None)
            cb_w = None if cb is None else getattr(cb, 'W', None)
            lit_key = (
                id(s.owner),
                id(inputs.current), getattr(inputs.current, '_version', None),
                id(cb_w), None if cb_w is None else getattr(cb_w, '_version', None),
            )
            cached_lit = getattr(self, '_lit_symbols_cache', None)
            if cached_lit is not None and cached_lit[0] == lit_key:
                lit = cached_lit[3]
            else:
                lit = lit_symbols(s.owner, inputs.current)
                self._lit_symbols_cache = (lit_key, inputs.current, cb_w, lit)
        pool_tail = _pool_tail_of(pool_carry)
        # After a remember the attention network reads the residual in place
        # of the open field: what the WFF has not yet accounted for. The
        # tensor is kept until the cover changes, so a round's caches hold.
        opened = s.held
        if rem_carry is not None:
            cover = rem_carry[-1]
            kept = getattr(self, '_residual_cache', None)
            if (not torch.compiler.is_compiling() and kept is not None
                    and kept[0] is s.held and kept[1] is cover):
                opened = kept[2]
            else:
                width = cover.shape[1]
                opened = torch.cat((residual_field(s.held[:, :width], cover), s.held[:, width:]), dim=1)
                if not torch.compiler.is_compiling():
                    self._residual_cache = (s.held, cover, opened)
        cog = inputs.cognitive_state(
            opened,
            tail_seats=pool_tail,
            bind_slots=(s.bind_slots if pool_tail is not None else 0),
        )
        att_net = getattr(s, 'attention_network', None)
        use_att_net = (
            att_net is not None
            and self.supplied is None
            and (torch.compiler.is_compiling() or 'menu_scores' not in chooser.__dict__)
        )
        attention_units = None
        if (use_att_net or s.read is not None) and self.supplied is None:
            att_proj = getattr(chooser, 'attention_proj', None)
            compiling = torch.compiler.is_compiling()
            needs_units = (
                use_att_net
                or compiling
                or self.model.training
                or getattr(s, 'attention_proj_active', False)
            )
            if needs_units:
                if compiling:
                    place_state = s.observation.request_state(self.model.where_registry, inputs.where)
                    if use_att_net:
                        attention_units = att_net.encode_round(cog, left, place_state, held_stack)
                    else:
                        attention_units = s.read.encode_cognitive_state(cog, left, place_state, held_stack)
                elif not getattr(s, 'present_any', True):
                    width = att_net.width if use_att_net else s.read.width
                    attention_units = inputs.memory.new_zeros((len(open_rows), width))
                else:
                    att_key = (
                        id(opened), getattr(opened, '_version', None),
                        id(inputs.memory), getattr(inputs.memory, '_version', None),
                        id(inputs.where), getattr(inputs.where, '_version', None),
                        id(s.observation.when_code), getattr(s.observation.when_code, '_version', None),
                        id(left), getattr(left, '_version', None),
                        None if held_stack is None else tuple((id(t), getattr(t, '_version', None)) for t in held_stack),
                        None if pool_tail is None else (id(pool_tail), getattr(pool_tail, '_version', None)),
                        bool(torch.is_grad_enabled()),
                        None if att_proj is None else getattr(att_proj.weight, '_version', None),
                        bool(use_att_net),
                    )
                    cached_att = getattr(self, '_attention_units_cache', None)
                    if cached_att is not None and cached_att[0] == att_key:
                        attention_units = cached_att[1]
                    else:
                        place_state = s.observation.request_state(self.model.where_registry, inputs.where)
                        if use_att_net:
                            attention_units = att_net.encode_round(cog, left, place_state, held_stack)
                        else:
                            attention_units = s.read.encode_cognitive_state(cog, left, place_state, held_stack)
                        self._attention_units_cache = (
                            att_key,
                            attention_units,
                            (opened, inputs.memory, inputs.where, left, held_stack, pool_tail),
                        )
        tree_key = round_key(chooser, held_stack, cog.opened, lit)
        precomputed_menu = None
        if use_att_net and attention_units is not None:
            precomputed_menu = att_net.dispatch_scores(
                attention_units,
                tree_key,
                prefix=prefix,
                loop_context=loop_context,
                delimiter_context=inputs.delimiter_context,
                separate=chooser.separate_chooser,
            )
        rounds, operator, rows, rule, push, tree = rounds.choose(
            chooser, tree_key, left,
            delimiter_context=inputs.delimiter_context, prefix=prefix, rules=rules,
            done_open=done_open, open_rows=open_rows, push_open=push_open, tree_open=tree_open,
            reverse_open=reverse_open, loop_context=loop_context, learned_legality=learned,
            rule_exec=rule_exec, attention_units=attention_units, precomputed_menu=precomputed_menu,
            **self._round_options(rounds.turn))
        return rounds, left, operator['fragment'], rows, rule, push, tree, operator['failed'], operator['reverse'], attention_units

    def _read_round(self, state, rounds, inputs, held_stack, scheduled, pushed, *, attended=None,
                    attention_units=None):
        """The look of one round of the loop, for the rows ``scheduled``
        names (``left``, the fragment ``kind``, ``rows``): the round's choice
        is the loop's own (:meth:`_choose_round`). ``pushed`` is what the
        round's ``enqueue`` wrote of the round's record (:meth:`_enqueue`)."""
        s = self._walk_state
        model = self.model
        owner, bank, concepts, W, live = s.owner, s.bank, s.concepts, s.W, s.live
        forecasts, observation, read, held = s.forecasts, s.observation, s.read, s.held
        stream, word_slots = s.stream, s.word_slots
        regions = None if s.compiling else s.regions
        own, memory, observed, current, delimiter_context, where, observations, _, history = inputs
        primed = None if observed is None else (observed, memory)
        turn = state.taken
        left, kind, rows = scheduled
        if self.supplied is None and attention_units is not None:
            units = attention_units
        else:
            x = read.given(held, memory, left)
            units = read.units(x, observation.request_state(model.where_registry, where), held_stack)
        if regions:
            from ConceptSpread import definition_depth
            _store = owner._concept_allocator.layer(0)
            _V = int(owner.nVectors)
            _store.spread_indices(_V, own.device)
            definition_depth(_store, _V, _store.inventory_indices(_V, own.device))
            owner._oz_keyed_rows(own.device)
            owner._mark_bank_dynamic(bank)
            owner._mark_owner_sparse_dynamic(own.device)
            for _t in (own, concepts, state.known):
                if torch.is_tensor(_t) and _t.ndim >= 2 and _t.shape[1] >= 2:
                    torch._dynamo.maybe_mark_dynamic(_t, 1)
        target = None
        if self.supplied is not None:
            target = self._supplied(state)
            request = word_request(model, concepts, target)
        else:
            request = attend(model, units)
        # The forecast is made by the same map as the look, at the same field.
        current = current.transpose(0, 1)[:, :, None]
        previous = None if observed is None else observed.transpose(0, 1)
        anticipated = (None if self.look_credit is None else
                       self.look_credit.forecast(request, current, previous, attended=attended))
        unread = live & ~state.accepted & rows[:, None]
        if regions and unread.ndim >= 2 and unread.shape[1] >= 2:
            torch._dynamo.maybe_mark_dynamic(unread, 1)
        narrow_field = s.narrow_fn
        ckpt_narrow = getattr(model, '_checkpoint_narrow', None)
        use_ckpt_narrow = (len(rows) > 4) if ckpt_narrow is None else bool(ckpt_narrow)
        if (use_ckpt_narrow and not s.compiling and torch.is_grad_enabled()
                and (request.requires_grad or current.requires_grad or own.requires_grad
                     or (previous is not None and previous.requires_grad))):
            from torch.utils.checkpoint import checkpoint
            from Understanding import ConceptualField
            _meta = []
            captured = [False]
            field_caps = self._native_field_caps
            known = state.known

            def _narrow_ckpt(req, cur, own_in, *opt_prev):
                kw = {'field_caps': field_caps, 'return_state': True}
                if opt_prev:
                    kw['previous'] = opt_prev[0]
                lf, ext, wds, lkd, lt, perc, inv, lstate = narrow_field(
                    model, bank, req, own_in, concepts, known, unread, cur, **kw)
                has_wires = lf.wires is not None
                if not captured[0]:
                    captured[0] = True
                    _meta.append((
                        lf.concept_ids.detach() if torch.is_tensor(lf.concept_ids) else lf.concept_ids,
                        lf.where.detach() if torch.is_tensor(lf.where) else lf.where,
                        lf.when.detach() if torch.is_tensor(lf.when) else lf.when,
                        lf.percepts.detach() if torch.is_tensor(lf.percepts) else lf.percepts,
                        ext.detach() if torch.is_tensor(ext) else ext,
                        perc,
                        inv.detach() if torch.is_tensor(inv) else inv,
                        has_wires,
                        None if lf.wires is None else lf.wires.detach(),
                    ))
                return ((lf.evidence, wds, lkd, lt, lstate, lf.wires) if has_wires
                        else (lf.evidence, wds, lkd, lt, lstate))

            ckpt_args = (request, current, own, previous) if previous is not None else (request, current, own)
            out_t = checkpoint(_narrow_ckpt, *ckpt_args, use_reentrant=False, preserve_rng_state=False)
            cids, fwhere, fwhen, fpercepts, extent, perceived, inventory_rows, has_wires, cached_wires = _meta.pop()
            evidence, words, looked, lit, look_state = out_t[:5]
            wires = out_t[5] if has_wires else cached_wires
            look_field = ConceptualField(cids, evidence, fwhere, fwhen, fpercepts, wires)
        else:
            look_field, extent, words, looked, lit, perceived, inventory_rows, look_state = narrow_field(
                model, bank, request, own, concepts, state.known, unread, current,
                field_caps=self._native_field_caps, return_state=True,
                **({} if previous is None else dict(previous=previous)))
        if not perceived.keys and getattr(bank, 'row_keys', ()):
            from dataclasses import replace as _dc_replace
            perceived = _dc_replace(perceived, keys=bank.row_keys)
        next_field = at_rows(inventory_rows, look_field, int(owner.nVectors), len(rows),
                             detach=not (s.has_field_ops or s.has_act))
        percepts, kept, where = self._seen(observation, bank, lit, looked, where, rows)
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
        # forecast and stay valid while other paths run.
        kind_forecast = None if prediction is None else (
            forecasts.higher_rows, prediction[:, forecasts.order_zero_width:, 0])
        if model.training and model._sentence_training and kind_forecast is not None:
            measurements['kind_forecast'] = kind_forecast[1]
        entry = dict(field=look_field, extent=extent, active=rows, surprise=surprise, prediction=prediction, measurements=measurements)
        replay = masked = None
        exploit = state.exploit
        if exploit is not None and exploit.actions.shape[1]:
            width = exploit.actions.shape[1]
            slot = torch.as_tensor(turn, device=words.device).clamp_max(width - 1).reshape(1)
            action = exploit.actions.index_select(1, slot)[:, 0]
            replay = torch.where((turn < width) & (turn < state.replay_until), action, -1)
            masked = torch.where((turn < width) & (state.departure == turn), action, -1)
        if target is not None:
            replay = torch.where(target >= 0, target, -1 if replay is None else replay)
        from Attention import occurrence_probabilities, select_occurrence
        probabilities = occurrence_probabilities(words)
        index, proposal = select_occurrence(probabilities, sample=model.training, replay=replay,
                                            masked=masked, return_proposal=True)
        others = (probabilities.detach().gt(0).sum(-1) - 1).clamp_min(0)
        probability = probabilities.gather(1, index.clamp_min(0)[:, None])[:, 0]
        index = torch.where(rows, index, -1)
        where = observation.observe_look(bank.where, index, where)
        alternatives = (others > 0) & rows & (index >= 0) & (self.supplied is None)
        occurrences = history.occurrences.append(index, alternatives, probability, torch.where(rows, proposal, 0.))
        history = history._replace(occurrences=occurrences)
        inputs = inputs._replace(history=history)
        state.history = occurrences
        state.taken = state.taken + 1
        found = index >= 0
        if anticipated is not None:
            term = self.look_credit.measure(
                anticipated, torch.where(found[:, None], where, -1),
                _core_fn=regions.get('occurrence_credit_observe') if regions else None)
            if term is not None:
                measurements.update(zip(('error', 'mass', 'scored'), term, strict=True))
        before = None if primed is None else primed[0]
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
                unit, own, memory, primed, fragment_leaf = s.look_fn(
                    model, owner, bank, state, where,
                    look_field, inventory_rows, extent, words, rows, index, found,
                    request, own, memory, stream, word_slots, primed, kind_arg, spread_graph)
            else:
                unit, own, memory, primed, fragment_leaf = Attends._look_and_spread(
                    self, model, owner, bank, state, where,
                    look_field, inventory_rows, extent, words, rows, index, found,
                    request,
                    own, memory, stream, word_slots, turn, primed,
                    kind=kind_arg)
        # The round's record: one row a round, a look's or a push's.
        choice = dict(pushed, scores=words.detach())
        if Attends._should_record_look_requests(self.model):
            choice['request'] = request.detach()
        slot = index.clamp_min(0)
        is_delim = found & state.delimiters[stream, slot]
        if model.languageSpace.delimiter_names:
            surface = model._staged_concepts_in.reshape(len(rows), -1)
            start = state.spans[stream, slot, 0].clamp(0, surface.shape[1] - 1)
            delimiter_context = model.languageSpace.read_delimiter(
                delimiter_context, surface[stream, start], is_delim)
        next_field = torch.where((found & ~is_delim)[:, None, None], next_field, inputs.current)
        return rounds, LookInputs(own, memory, None if primed is None else primed[0],
                                 next_field, delimiter_context, where, observations, before, history), (
                                     entry, choice, costs, unit, fragment_leaf, percepts, kept, rows, index, look_state)

    @staticmethod
    def _seen(observation, bank, lit, activity, previous, rows=None):
        """What a look has seen, shared by the open
        look and every look after its ``attend``: the rows of the first Pi
        its map lit most (:func:`returned`),
        and the place observed, the extent of the occurrences it passed (a
        look that then takes an occurrence observes that occurrence's place
        in its stead, ``observation.observe``), in ``rows`` (every row where
        not given)."""
        percepts, kept = returned(bank, lit)
        passed = (activity > 0) & (bank.span[..., 1] > bank.span[..., 0])
        if rows is not None:
            passed = passed & rows[:, None]
        # One place past every occurrence, so that a bank of none has a least.
        span = bank.span
        beyond = span.new_full((len(span), 1), torch.iinfo(span.dtype).max)
        start = torch.cat((torch.where(passed, span[..., 0], beyond), beyond), -1).amin(-1)
        end = torch.cat((torch.where(passed, span[..., 1], -1), -torch.ones_like(beyond)), -1).amax(-1)
        extent = torch.stack((start, end), -1)[:, None]
        where = observation.observe_look(extent, torch.where(passed.any(-1), 0, -1), previous)
        return percepts, kept, where

    @staticmethod
    def _trace(model, owner, observed, before, rows, request, *, open=False, previous=None, graph=None):
        """What a look's cycle leaves (:func:`RequestRead.prime`): masked on
        the way down by ``request`` carried down
        (:func:`Salience.concepts_asked`), or, ``open`` (the open look),
        nothing masked."""
        from RequestRead import prime
        asked = None
        if not open:
            from Salience import concepts_asked
            asked = concepts_asked(owner, request[:model.request_read.rows].detach(), previous).transpose(0, 1)
        if graph is None:
            return prime(model, owner, observed, before, rows, asked=asked)
        return prime(model, owner, observed, before, rows, asked=asked, graph=graph)

    def _held_slot(self, stack, pushed, index):
        """The chunk of the leaf a ``enqueue`` placed for the word ``index``
        ``[B]``, found by the word's ``.where`` band
        (:meth:`Memory.STMChunks.locate`); ``-1`` where none."""
        from PrependedSymbols import word_view
        slot = torch.full_like(index, -1)
        bands = word_view(self.model.inputSpace, 'symbol_where')
        if torch.is_tensor(bands) and stack is not None:
            stream = torch.arange(len(index), device=index.device)
            band = bands[stream, index.clamp(0, bands.shape[1] - 1)].detach()
            slot = torch.where(pushed, STMChunks.locate(stack, band), -1)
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
        """The readings of every slot STM holds (:meth:`Memory.STMChunks.held_percepts`,
        as the looks ended), side by side, each slot one reading
        (:func:`slot_readings`): what was seen as an overview and in detail,
        nothing merged. An image's readings, which no look reads, stand after
        them as the opening read them."""
        opened = self._opening['field']
        s = self._walk_state
        if self.model.languageSpace.motor_output_enabled():
            from Understanding import MotorCortex
            if self._painted is None:
                return MotorCortex.silent(opened)
            return slot_readings(self.model, *self._painted[:3], motor=True)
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
        """What the row's one output is painted from, as the looks ended
        (``percepts``, ``activity`` and ``.where`` wires, each a column a
        reading): what ``act`` painted in the rows that acted, and in a row
        that never did everything its tree holds, the ``act`` of its close
        (:meth:`Memory.STMChunks.held_percepts`)."""
        if self._painted is None:
            return self._held
        acted = (self._painted[3] > 0) | getattr(self, '_motor_output', False)
        return tuple(torch.where(acted.reshape(-1, *([1] * (whole.ndim - 1))), part.to(whole), whole)
                     for part, whole in zip(self._painted[:3], self._held))

    def end(self):
        """Close the path's looks: with the unit delay, its kept field is
        written into the delay; what STM holds of the looks is kept for the
        field at ``done`` (:meth:`field_at_done`); the walk's reading is
        returned."""
        s = self._walk_state
        if s is None:
            self.model.conceptualSpace.stm.model_state.look_history = None
        else:
            s.observation.last_where = self._look_inputs.where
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
                s.observation.look_costs = history.errors, history.active
            s.observation.look_history = None
        if s is not None and self._look_inputs.observed is not None:
            Attends._commit(s.owner, self.final, post=self._look_inputs.current.detach())
        self.done_field = None
        self._node_rows_cache = None
        self._attention_units_cache = None
        if s is not None and self._stack is not None:
            self._held = STMChunks.held_percepts(self._stack())
        return self.walk.reading()

    def _opening_primed(self, model, owner, B, held):
        """This sentence's look zero, ``(observed, trace)``, each ``[B, V,
        2]``: the field kept at the opening, and what the opening's cycle
        leaves from the current observation alone: the open look's cycle,
        attention fully open (:meth:`_trace`). Every path of the sentence starts from it, so
        a path's looks read nothing another path wrote; it is made once, by
        the first path."""
        if self.prior is not None and getattr(self.prior, 'opening_primed', None) is not None:
            self.opening_primed, self.opening_before = self.prior.opening_primed, self.prior.opening_before
        else:
            owner._make_delay('concept', held.shape[1], B, held.device)
            observed = owner._concept_delay_opening.transpose(0, 1).clamp(0., 1.).clone()
            # The open look's cycle: attention fully open, nothing masked.
            self.opening_primed = (observed, Attends._trace(model, owner, observed, None, None, None, open=True))
            # What the opening had one step back: the opening before it.
            self.opening_before = owner._concept_delay_previous.transpose(0, 1).clone()
        return self.opening_primed

    @property
    def final(self):
        """The prior observation, current observation and priming trace of the kept path."""
        inputs = self._look_inputs
        if inputs is not None and inputs.observed is not None:
            return inputs.previous, inputs.observed, inputs.memory
        return None

    @staticmethod
    @torch.no_grad()
    def _commit(owner, final, post=None):
        """Write a path's kept field into the unit delay: what is one step
        back, what the last look observed, and the trace."""
        before, observed, trace = final
        owner._concept_delay_previous.copy_(before.transpose(0, 1))
        owner._concept_delay_current.copy_(observed.transpose(0, 1))
        owner._concept_trace.copy_(trace.transpose(0, 1))
        post_buf = getattr(owner, '_concept_delay_post', None)
        if post_buf is not None:
            src = observed if post is None else post
            post_buf.copy_(src.transpose(0, 1))

    @staticmethod
    def keep(paths, winners):
        """At a sentence's end the kept field of each stream's winning path
        (``winners`` ``[B]``, an index into ``paths``) is what the unit delay
        holds; a discarded path leaves nothing in it."""
        held = [getattr(path, 'final', None) for path in paths]
        first = next((value for value in held if value is not None), None)
        if first is None:
            return
        owner = next(path for path in paths if getattr(path, 'final', None) is not None).model._concept_owner()
        held = [first if value is None else value for value in held]
        posts = [getattr(getattr(path, '_look_inputs', None), 'current', None) for path in paths]
        first_post = next((p for p in posts if p is not None), None)
        posts = [first_post if p is None else p for p in posts]
        streams = torch.arange(len(winners), device=winners.device)
        post = None if first_post is None else torch.stack(posts, 1)[streams, winners]
        Attends._commit(owner, tuple(torch.stack([value[part] for value in held], 1)[streams, winners]
                                   for part in range(3)), post=post)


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
    ``attendedPercepts`` rows of the first Pi of greatest value under its
    map ``values`` ``[R, B]`` (of ``bank.rows``, :func:`lit_rows`), each
    row, ``index`` ``[B, A]`` (``-1`` for none), and its value, ``activity``
    ``[B, A]``, which keeps its gradient to the request that made the map.
    What rows and where rows come back in one list."""
    return strongest(bank.rows, values)


def split_entry(language, stm, gate, choice):
    """A reverse rule on the STM tree: in each row of ``gate`` ``[B]`` with a
    root, the oldest entry's value is taken apart by ``.reverse()`` of the
    module of the rule ``choice`` ``[B]`` (an index of the generate faces,
    ``language._generate_binary_ops`` then ``_generate_unary_ops``), and the
    entry is replaced by its parts, first part oldest
    (:meth:`Memory.STMChunks.split`); a unary rule leaves one part. The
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
    root = STMChunks.root(stm)
    live = gate.reshape(-1).bool() & (root >= 0) & (choice >= 0) & (choice < len(ops))
    parent = STMChunks.parse_read(stm[STMChunks.BUFFER], root)
    left, right, split = parent, parent, torch.zeros_like(live)
    indices = range(len(ops)) if torch.compiler.is_compiling() else choice[live].unique().tolist()
    for index in indices:
        selected = live & (choice == index)
        # Another row's value never enters this module's graph.
        options = {}
        if index == getattr(language, 'name_action', None):
            rows = STMChunks.parse_read(stm[STMChunks.ROWS], root)
            options['reference_rows'] = torch.where(selected, rows, -1)
        parts = reversed_parts(getattr(ops[index], 'gl', ops[index]),
                               torch.where(selected[:, None], parent, .5), **options)
        if parts is None or len(parts) != (2 if index < binary else 1):
            continue
        left = torch.where(selected[:, None], parts[0].to(parent), left)
        right = torch.where(selected[:, None], parts[-1].to(parent), right)
        split = split | selected
    return STMChunks.split(stm, split, left, right, choice < binary)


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


def strongest(row_ids, values):
    from BasicPercepts import attended_capacity
    A = attended_capacity()
    if values.ndim == 3 and values.shape[-1] == 2:
        values = values.clamp_min(0.).sum(-1)
    R, B = values.shape
    k = min(A, R)
    if not k:
        return torch.full((B, A), -1, dtype=torch.long, device=values.device), values.new_zeros(B, A)
    rows = torch.as_tensor(row_ids, dtype=torch.long, device=values.device)
    top, at = values.transpose(0, 1).topk(k, dim=-1)
    filled = top > 0
    index = torch.where(filled, rows.index_select(0, at.flatten()).reshape(B, k), -1)
    return F.pad(index, (0, A - k), value=-1), F.pad(top * filled, (0, A - k))


def look_place(bank, activity):
    """A look's ``.where`` band ``[B, wires]``: the where wires of the least
    place its map passed (an occurrence whose activity ``[B, occurrences]``
    is above nothing), weighed by its share there in the gradient
    alone: the wires keep their value, a row of the grid, so that the way
    back places them (:func:`FieldReverse.where_match`); nothing where none
    passed or the bank has no wires."""
    if bank.registry is None:
        return None
    share = activity
    start = bank.span[..., 0]
    passed = (share > 0) & (bank.span[..., 1] > start)
    # One place past every occurrence, so that a bank of none has a least.
    beyond = start.new_full((len(start), 1), bank.registry.capacity)
    least = torch.cat((torch.where(passed, start, beyond), beyond), -1).amin(-1)
    weight = F.pad(torch.where(passed & (start == least[:, None]), share, 0.), (0, 1)).amax(-1)
    wires = bank.registry.band(torch.where(passed.any(-1), least, -1)).to(share)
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


def slot_readings(model, percepts, activity, wires, *, motor=False):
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
    knowing, binding, _, _, _ = bound_content(owner, perception)
    args = binding[2], knowing, where, when, None, wires * filled[..., None]
    if motor:
        from Understanding import MotorCortex
        return MotorCortex(*args, motor_activity=held)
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


def round_key(chooser, stack, like, symbols=None):
    """The state one round of the compose loop reads, ``[B, D]`` at the
    chooser's width: what the chooser reads of the STM tree and of the
    activations over symbols ``symbols`` (:func:`RequestRead.lit_symbols`),
    the same for every operator of its menu
    (:meth:`Language.OperationSelectionLayer.tree_read`); zeros where there is
    neither. ``like`` ``[B, ...]`` gives the rows and the device."""
    if stack is None and symbols is None:
        return like.new_zeros(len(like), int(chooser.d_model))
    return chooser.tree_read(stack, symbols).to(like).expand(len(like), -1)
