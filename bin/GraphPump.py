"""One Attention decision between a sensory ascent and a shared descent."""
from dataclasses import replace
from typing import NamedTuple

import torch


class Pump(NamedTuple):
    # Physical rows, streams, evidence lanes. These describe the *next* encounter.
    expected: torch.Tensor
    focus: torch.Tensor
    feedback: torch.Tensor
    completed: tuple | None = None
    node: torch.Tensor | None = None
    seed: torch.Tensor | None = None

    def reset(self, mask, opening):
        return Pump(torch.where(mask[None, :, None], opening.expected, self.expected),
                    torch.where(mask[None, :, None], opening.focus, self.focus),
                    torch.where(mask[:, None], 0., self.feedback),
                    self.completed,
                    None if self.node is None else torch.where(mask, -1, self.node),
                    None if self.seed is None else torch.where(mask[:, None, None], 0., self.seed))


def opening(model, walk, inputs, live):
    from architecture import WHERE_WIRES
    current = inputs.current
    carrier = getattr(model, '_sentence_order_zero_reverse', None)
    held = getattr(carrier, '_pump_bottom', None)
    rows = walk.bank.row_ids
    # Without reconstruction (e.g. standalone reading) start fully open.
    if held is None:
        expected = current.new_ones(len(rows), len(current), 2)
    else:
        signed = held.index_select(0, rows)
        if live is not None and signed.shape[-1] == live.shape[-1]:
            signed = torch.where(live[None], signed, 0.)
        expected = torch.stack((signed.relu().amax(2), (-signed).relu().amax(2)), -1).clamp_max(1)
    focus = current.transpose(0, 1).detach().contiguous()
    return Pump(expected.to(current), focus,
                current.new_zeros(len(current), WHERE_WIRES + 2),
                node=current.new_full((len(current),), -1, dtype=torch.long), seed=torch.zeros_like(current))


def gate(percepts, expected, beta):
    """Keep the raw bank for targets. Apply modality once before Order 0."""
    from SensoryField import encounter
    values = encounter(percepts.values, expected[:, :, None].to(percepts.values), beta).experience
    return replace(percepts, values=values)


class Peak(NamedTuple):
    row: torch.Tensor
    identity: torch.Tensor
    place: torch.Tensor
    evidence: torch.Tensor


def strongest_concept(evidence, rows, ids, live, capacity):
    """One actual concept/reading pair per stream, across all orders.

    Rank by total For + Against activity. Keep both lanes of the same
    witness and prefer the earlier location on an exact tie.
    """
    seats, batch, width, _ = evidence.shape
    if not seats or not width:
        none = live.new_full((batch,), -1, dtype=torch.long)
        return Peak(none, none, none, evidence.new_zeros(batch, 2))
    rows = rows[:, None].expand(-1, batch) if rows.ndim == 1 else rows
    ids = ids[:, None].expand(-1, batch) if ids.ndim == 1 else ids
    valid = (rows >= 0) & (rows < capacity)
    score = evidence.detach().clamp_min(0).sum(-1)
    strength, seat = score.masked_fill(~valid[..., None], 0.).max(0)
    power, place = strength.masked_fill(~live, 0.).max(1)
    stream = torch.arange(batch, device=place.device)
    at = seat[stream, place]
    ok = power > 0
    return Peak(torch.where(ok, rows[at, stream], -1),
                torch.where(ok, ids[at, stream], -1),
                torch.where(ok, place, -1),
                torch.where(ok[:, None], evidence[at, stream, place], 0.))


def attend(current, emphasis, selected, *, owner=None, combine="add"):
    """A highlight adds evidence. The ordinary reverse supplies its sensory effect."""
    from IntensionProcess import apply
    boost = torch.where(selected[None, :, None, None], emphasis.clamp_min(0.), 0.)
    return apply(owner, current, boost, combine=combine).clamp(0., 1.)


def output(canvas, junctions, capacity):
    """Accept a motor junction write and return only this pump's feedback."""
    from MotorCortex import sum_stroke
    from Meaning import require_sentence_tensor
    ids, activity, where, pressure = junctions
    valid = (ids >= 0) & (activity > 0)
    strength = torch.where(valid, activity, 0.)
    drive = torch.where(valid.any(1), pressure, 0.)
    write = drive > 0
    old_ids, _, addresses, count = canvas
    same = (old_ids >= 0).any(-1) & (addresses == where[:, None]).all(-1)
    room = same.any(1) | (count < old_ids.size(1))
    require_sentence_tensor(~write | room, 'motor junction exceeds canvas capacity',
                            OverflowError, streams=True)
    accepted = write & room
    stroke = (torch.where(valid, ids, -1)[:, None], strength[:, None], where[:, None])
    canvas = sum_stroke(canvas, stroke, torch.where(room, drive, 0.))
    return canvas, junctions._replace(activity=strength).feedback(accepted, capacity)


class Ascent(NamedTuple):
    """One cached encounter. Never opens a new sentence or advances STM."""
    owner: object
    bank: object
    activity: torch.Tensor
    previous: object
    caps: object
    proprio: object
    expectation: torch.Tensor
    beta: float
    attachment: object
    percepts: object = None
    composition: object = None

    def perceive(self):
        return self._replace(percepts=self.owner.basic_percepts.read_bank(self.bank, self.activity))

    def cognize(self, owner):
        from SentenceAttends import bound_content
        reading = gate(self.percepts, self.expectation, self.beta)
        return self._replace(composition=bound_content(
            owner, reading, self.previous, self.caps, proprio=self.proprio, attachment=self.attachment))

    def symbols(self):
        from Understanding import ConceptualField
        knowing, binding, zero, acts, selected = self.composition
        wires = self.owner._reading_wires(self.bank, None)
        field = ConceptualField.from_composition(binding[2], knowing, self.percepts.where,
                                                 self.percepts.when, wires)
        return field, self.percepts, binding, zero, acts, selected


class Descent(NamedTuple):
    reader: object
    inputs: object
    before: object
    previous_stm: object
    buffer: object
    active: torch.Tensor
    tree: torch.Tensor
    encoded: object
    acting: object
    tail: object
    live: object
    enabled: object
    observed: object
    source: object = None
    seed: object = None
    brush: object = None
    articulation: object = None
    down: object = None
    learning: object = None


def intent(tick):
    """SS resolves the selected tree operand and motor intent."""
    from Memory import STMChunks
    reader, inputs, before, previous_stm, buffer, active, tree, encoded, acting, tail, live, enabled = tick[:12]
    s = reader._walk_state
    owner = s.owner
    names = reader.model.languageSpace.TREE_OPERATORS
    articulation = None
    # Ordinary activation directs the next encounter via this descent.
    source = inputs.current.transpose(0, 1).unsqueeze(2)
    if ('visualize' in enabled or 'extend' in enabled) and previous_stm is not None:
        from IntensionProcess import present_stm_root
        root = present_stm_root(owner, previous_stm, before.current,
                                quantize_unidentified=s.quantize_unidentified)
        use_root = tree == names.index('visualize')
        if 'extend' in enabled:
            empty = source.abs().amax((0, 2, 3)) == 0
            use_root = use_root | (empty & (tree == names.index('extend')))
        rooted = use_root & (STMChunks.root(previous_stm) >= 0)
        source = torch.where(rooted[None, :, None, None], root, source)
    seed = source
    canvas = buffer.painted
    brush = None
    if canvas is not None and s.has_act:
        motor, brush, articulation = reader._act(before, acting, canvas, pool_tail=tail,
                                                 encoded=encoded, cur_live=live, propose=True)
        source = (source + motor * acting[None, :, None, None]).clamp(0., 1.)
    source = torch.where(active[None, :, None, None], source, 0.)
    return tick._replace(source=source, seed=seed, brush=brush, articulation=articulation)


def descend(owner, tick):
    """CS inverts all conceptual orders once for the shared intent."""
    import Salience
    reader, before, source = tick.reader, tick.before, tick.source
    prior = before.observed
    session = getattr(reader.model, '_inverse_session', None)
    local = session is not None and reader.model.training and torch.is_grad_enabled()
    learning = session.receipts if local else None
    down, = Salience.imagine(owner, (source,),
                             previous=(None if prior is None else prior.transpose(0, 1),),
                             replay=True, learning=learning)
    return tick._replace(down=down, learning=learning)


def bottom_rows(bank, articulation, capacity):
    """Fixed-width union of observed and articulable addresses, with holes.

    Preserve the observation order for credit and give each output a single
    physical address even if several lexical entries name the same percept.
    """
    if articulation is None:
        return bank, None, None
    extra = articulation.percepts
    lexical = getattr(articulation, 'lexical', None)
    raw = torch.cat((bank, extra.reshape(-1)))
    if lexical is not None:
        raw = torch.cat((raw, lexical.percepts.reshape(-1)))
    valid = (raw >= 0) & (raw < capacity)
    addresses = raw.masked_fill(~valid, capacity)
    positions = torch.arange(len(raw), device=raw.device)
    first = positions.new_full((capacity + 1,), len(raw)).scatter_reduce(
        0, addresses, positions, 'amin')
    slot = first[addresses]
    unique = valid & (positions == slot)
    def project(values, start):
        destinations = slot.narrow(0, start, values.numel()).view_as(values)
        return destinations.masked_fill((values < 0) | (values >= capacity), -1)
    projected = articulation._replace(percepts=project(extra, len(bank)))
    if lexical is not None:
        projected = projected._replace(lexical=lexical._replace(
            percepts=project(lexical.percepts, len(bank) + extra.numel())))
    return addresses.masked_fill(~unique, 0), unique, projected


def manifest(tick):
    """PS exposes the sensory expectation and emits from the same junctions."""
    import Salience
    from SentenceAttends import strongest
    (reader, inputs, before, _, buffer, active, tree, _, acting, _, _, enabled, observed,
     source, seed, brush, articulation, down, learning) = tick
    s = reader._walk_state
    owner = s.owner
    names = reader.model.languageSpace.TREE_OPERATORS
    canvas = buffer.painted
    rows, valid, articulation = bottom_rows(s.bank.row_ids, articulation, owner.basic_percepts.capacity)
    known = Salience.past(owner, down[..., 0])
    bottom = Salience.rows_asked_lanes(owner.order_zero, rows, down, charted=True, known=known).squeeze(2)
    if valid is not None:
        bottom = bottom * valid[:, None, None]
    expected = bottom[:len(s.bank.row_ids)]
    if learning is not None:
        # Match the upward encounter with its own downward target at the
        # same physical rows. No second inverse or speculative witness.
        raw = observed.values.detach().amax(2, keepdim=True)
        raw = torch.where(active[None, :, None, None], raw, 0.)
        decoded = (expected[..., 0] - expected[..., 1]).detach().unsqueeze(2)
        ids = s.bank.row_ids
        learning.append((owner, 0, (ids, raw, ids, decoded, down[:owner.order_zero.nOutput].detach())))
    activity = (bottom[..., 0] - bottom[..., 1]).relu()
    if brush is not None:
        where, pressure = brush
        motor = activity if articulation is None else articulation.activity(activity)
        ids, power = strongest(rows, motor)
        from Proprioception import MotorJunctions
        junctions = MotorJunctions(ids, power, where, acting * pressure.flatten())
        canvas, feedback = output(canvas, junctions, owner.basic_percepts.capacity)
        buffer = buffer._replace(painted=canvas)
    else:
        from architecture import WHERE_WIRES
        feedback = source.new_zeros(len(active), WHERE_WIRES + 2)
    if 'imagine' in enabled and buffer.surface is not None:
        image = buffer.surface.imagine(bottom.detach(), tree == names.index('imagine'), rows=rows, valid=valid)
        buffer = buffer._replace(surface=buffer.surface.commit_image(image))
    if 'visualize' in enabled or ('imagine' in enabled and buffer.surface is None):
        take = tree == names.index('visualize')
        if buffer.surface is None:
            take = take | (tree == names.index('imagine'))
        take = take & (buffer.unit < 0)
        ids, power = strongest(rows, bottom)
        buffer = buffer._replace(percepts=torch.where(take[:, None], ids, buffer.percepts),
                                 activity=torch.where(take[:, None], power, buffer.activity))
    field = down.squeeze(2)
    for name in ('parts', 'extend', 'intend'):
        if name in enabled:
            value = field
            if name == 'extend':
                from IntensionProcess import merge_extension
                up = before.current.transpose(0, 1).unsqueeze(2)
                value = merge_extension(owner, seed, up, down).squeeze(2)
            elif name == 'intend':
                from IntensionProcess import peak
                value = peak(seed, before.current.transpose(0, 1).unsqueeze(2), down).squeeze(2)
            changed = torch.where((tree == names.index(name))[:, None, None],
                                  value.transpose(0, 1), inputs.current)
            inputs = inputs.with_cognitive(inputs.cognitive_state().with_symbols(changed))
    # Move the unit delay exactly once. The ascent is the observation.
    # The descending prediction contributes to priming only.
    from ConceptSpread import union
    st = inputs.state
    up = before.state.symbols.detach()
    decay = float(getattr(owner, '_priming_decay', .9))
    trace = union(before.current.detach().clamp(0, 1), field.detach().transpose(0, 1).clamp(0, 1),
                  decay * before.memory.detach().clamp(0, 1))
    live = active[:, None, None]
    trace = torch.where(live, trace.to(before.memory), before.memory)
    primed = torch.cat((trace, st.primed[:, st.effective_base:]), 1)
    if st.observed is not None:
        st = st._replace(observed=torch.where(live, up, st.observed),
                         previous=torch.where(live, st.observed, st.previous))
    inputs = inputs._replace(state=st._replace(primed=primed))
    if s.attention_network.viterbi_credit:
        expected = expected.detach()
    return inputs, buffer, Pump(expected, field.detach().contiguous(), feedback)


def register(reader, rounds, state, inputs, buffer, outgoing, active, live, sent_turn):
    """Publish prior command, motor feedback and cognitive time together."""
    from Proprioception import SEATS, last_round, seated, where_code
    from RowTime import encoder
    if not getattr(state.chooser, 'use_proprioception', False):
        return rounds
    model = reader.model
    step = rounds.turn.expand_as(active) if sent_turn is None else sent_turn
    clock = model.conceptualSpace.stm.model_state
    now = encoder().encode(clock.when_time + step)
    canvas = buffer.painted
    record = last_round(rounds, words_left=(live & ~state.accepted).any(-1),
        unit_pending=torch.zeros_like(active),
        motor_room=torch.ones_like(active) if canvas is None else canvas[3] < canvas[0].size(1),
        now=now, where=where_code(model.where_registry, inputs.where),
        stroke=outgoing.feedback[:, :-2], looked=None,
        motor_fill=None if canvas is None else canvas[3][:, None] / canvas[0].size(1))
    blink = reader._blink_column
    if blink is not None:
        record = torch.cat((record[:, :blink], record[:, blink+1:], record[:, blink:blink+1]), 1)
    own = reader._walk_state.attention_network.own
    # Reserve the first two spare rows after the established public record.
    record = torch.cat((record, outgoing.feedback[:, -2:]), 1)
    new = seated(record, rounds.seats[:, SEATS - own:])[..., 0]
    return rounds._replace(seats=torch.where((active & (step > 0))[:, None], new.to(rounds.seats), 0.))


def blank_segments(canvas, segments):
    return tuple(x.new_full((len(x), segments, *x.shape[1:]), -1 if i == 0 else 0)
                 for i, x in enumerate(canvas))


def seal(archive, canvas, segment, finished):
    """Seal only a completed segment, before rollover clears its cursor."""
    mask = (torch.arange(archive[0].size(1), device=segment.device) == segment[:, None]) & finished[:, None]
    return tuple(torch.where(mask.reshape(*mask.shape, *([1] * (new.ndim - 1))), new[:, None], old)
                 for old, new in zip(archive, canvas, strict=True))


def collect(archive):
    """Pack completed strokes in segment order without coalescing equal addresses."""
    counts = archive[3]
    width = archive[0].size(2)
    live = (torch.arange(width, device=counts.device) < counts[..., None]).flatten(1)
    index = torch.where(live, live.long().cumsum(1) - 1, live.size(1))
    def pack(values, fill):
        source = values.flatten(1, 2)
        wide = source.new_full((len(source), source.size(1) + 1, source.size(2)), fill)
        return wide.scatter(1, index[..., None].expand_as(source), source)[:, :-1]
    return pack(archive[0], -1), pack(archive[1], 0.), pack(archive[2], 0.), counts.sum(1)


def deposit(tree, peak, rows, codes, where, when, when_start, percepts, activity, stamp):
    """Write a single ascent witness, including its original sensory coordinates."""
    from Memory import STMChunks
    from architecture import WHERE_WIRES
    import torch.nn.functional as F

    width = tree[STMChunks.BUFFER].size(-1)
    value = F.pad(codes, (0, width - codes.size(-1)))
    if when_start is not None:
        value[:, when_start:when_start + 4] = when.to(value)
        if when_start >= WHERE_WIRES:
            value[:, when_start - WHERE_WIRES:when_start] = where.to(value)
    tree, slot = STMChunks.deposit(
        tree, value, rows & (peak.row >= 0), row=peak.row,
        activation=peak.evidence.sum(-1), truth=peak.evidence,
        where=where, when=when, chunk_state=stamp, replace_lowest_recency=True)
    tree, _ = STMChunks.hold(tree, percepts, activity, rows, slot)
    return tree, slot


def enqueue(reader, ascent, peak, pushing, grammar, publish):
    """Use the same reading for the concept, sensory support and state."""
    from SentenceAttends import reading_scope, strongest
    s = reader._walk_state
    place = peak.place.clamp_min(0)
    values = ascent[5].values
    sensory = values[:, s.stream, place]
    ids, activity = strongest(s.bank.row_ids, sensory)
    stamp = None
    if ascent[7] is not None:
        stamps, _ = ascent[7]
        scoped = reading_scope(s.bank, values.size(2))[s.stream, place]
        stamp = torch.nn.functional.pad(torch.where(scoped[..., None], stamps, 0.), (0, 0, 1, 0)).amax(1)
    return publish(peak, pushing, ids, activity, stamp, grammar)
