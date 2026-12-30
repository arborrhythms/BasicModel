"""Proprioception: the model's sense of its own activity.

A simple record of the previous mental state (Alec, 2026-12-11), one value
from 0 to 1 on each of its rows, and the one owner of the state the model
carries from step to step (:class:`CarriedState`). The record is read from
the rounds the loop already keeps (:class:`Attention.RoundHistory`), from
the loop's state as it stands and from the carried state, so it is no
second copy of any of them. Its rows, in order (:func:`rows`):

- one row for each operator on the menu, lit for the one that was drawn;
- the rows of :data:`LOOP_ROWS`;
- the now: the present of the clock in the encoder's own code
  (``Memory.ModelState.when_code``), a row to each of its wires;
- the place of the last stroke, as motor cortex holds it with the stroke
  (:func:`last_stroke`), a row to each wire;
- the fraction of the motor canvas that contains strokes.

Each round replaces the last, and no row carries a gradient. The rows on
either side of the stroke (:data:`SPARE`) are silent, so that the rows
after them keep their places in a saved model's readers.

The last seats are kept for two things no sensor writes:

- the newest opaque focus slice in :func:`summit_record`, outside the core seats; the 8-round focus ring lives on ``CognitiveState``;
- the model's own rows (:func:`latch_seats`), :data:`LATCH_ROWS` of them
  with a for and an against lane each. The descent writes what it asks of
  them and the next ascent reads them at order zero with the rest, so a
  concept can keep a state alive past the one-step delay
  (:func:`carried`).

The record is part of the field Attention reads: it takes reserved rows of
the cognitive state after the concepts' (:meth:`CognitiveState.with_proprioception`),
:data:`SEATS` of them, each row's presence on its for lane. Attention,
``look`` and ``act`` read the same rows, one value each, through the
round's shared encoding (``LookNetwork.Encoded.proprio``).

The rows have a range of places of their own (``WhereRegistry``,
``'proprioception'``). No input feeds them, and no look selects them:
the order-zero Sigma has an input for each
(``ConceptualSpace.proprioceptive_input``), given at every look after
the opening, so a concept of order zero holds an entry on one as on a
percept's row (doc/plans/2026-12-11-time-proprioception-and-implicit-raising.md).
"""
from typing import NamedTuple

import torch
import torch.nn.functional as F

#: The rows of the field kept for the record. A menu, the loop's rows and
#: the rest of the record must fit them.
SEATS = 256

#: The rows after the operators' own: the chosen operator did not run;
#: words are left unread; a unit was looked at and is not yet enqueued;
#: there is room for a stroke.
LOOP_ROWS = ('did_not_run', 'words_left', 'unit_pending', 'motor_room')

#: How many silent rows stand after the stroke, before the motor fill. A
#: where code's width of them stands before the stroke.
SPARE = 2


#: How many rows the model keeps for itself, a for and an against lane each.
LATCH_ROWS = 16

#: Persisted raw motor neuron state (text_raw[32] + intensity_raw[1]),
#: cleared only on reset/rollover, standing directly before the latches.
MOTOR_STATE_ROWS = 33


def motor_state_seats():
    """The seats holding the last emitted raw motor activations in ``[0, 1]``."""
    end = latch_seats().start
    return slice(end - MOTOR_STATE_ROWS, end)


def last_motor_state(canvas, *, like):
    """Last emitted raw motor activations ``[B, MOTOR_STATE_ROWS]`` in ``[0, 1]``,
    persisted across rounds and zero when the canvas is reset."""
    from RawMotor import WIDTH, unpack
    batch = like.shape[0]
    if canvas is None or canvas[0].size(-1) != WIDTH:
        return like.new_zeros(batch, MOTOR_STATE_ROWS)
    values, _, _, count = canvas
    index = (count - 1).clamp_min(0)[:, None, None].expand(-1, 1, WIDTH)
    latest = values.gather(1, index)[:, 0]
    action = unpack(latest)
    state = torch.cat((action.text_raw, action.intensity_raw), -1).clamp(0., 1.)
    return (state * (count > 0)[:, None].to(state)).to(like).detach()

def summit_width(dim, heads):
    """Mental, world, luminosity and reconstruction scalars follow all heads."""
    return (dim + 1) * heads + 4


def summit_record(core, focus, errors):
    """Expose the newest focus slice on ascent without duplicating the ring."""
    return torch.cat((core, focus.detach().flatten(1).to(core), errors.detach().to(core)), -1)


def latch_seats():
    """The seats of the model's own rows: the for lanes, then the against
    lanes, the last ``2 * LATCH_ROWS`` seats."""
    return slice(SEATS - 2 * LATCH_ROWS, SEATS)


def latch_inputs(owner, device=None):
    """The order-zero Sigma's inputs ``[LATCH_ROWS]`` for the for lanes of
    the model's own rows: where the descent asks of them."""
    first = owner.proprioceptive_input(latch_seats().start)
    return torch.arange(first, first + LATCH_ROWS, device=device)


def carried(kept, asked, decay):
    """The model's own rows after a pump, on their seats ``[B, 2 *
    LATCH_ROWS]``: ``kept`` as the pump found them, and ``asked`` ``[B,
    LATCH_ROWS, 2]``, what the descent asked of each row on each lane
    (nothing, where ``None``). A lane takes the greater of what it held
    and what is asked of it, held in 0 to 1; a row asked against and not
    for loses what it held for, and the other way about
    (:func:`SensoryField.combine_top_down`); then every lane fades by
    ``decay``. So a row that is lit at each pump stands at ``decay``, one
    left alone fades by ``decay`` a pump, and one lit against is cleared."""
    from SensoryField import combine_top_down
    held = kept.reshape(len(kept), 2, LATCH_ROWS).transpose(1, 2)
    if asked is None:
        return decay * kept
    asked = asked.to(held).clamp(0., 1.)
    written = combine_top_down(torch.maximum(held, asked), asked, alpha=0., mode='multiplicative')
    return decay * written.transpose(1, 2).flatten(1)


def seated(record):
    """The record ``[B, R]`` on its seats ``[B, SEATS, 2]``: presence on
    the for lane, nothing against, and the seats past the record silent."""
    if record.shape[-1] > SEATS:
        raise ValueError(f'proprioception has {SEATS} rows for its record; the record needs {record.shape[-1]}')
    presence = F.pad(record, (0, SEATS - record.shape[-1]))
    return torch.stack((presence, torch.zeros_like(presence)), -1)


def operator_slots(model, chooser):
    """Tree offset and total action columns in a round's proprioceptive record."""
    def count(name):
        column = getattr(chooser, name, None)
        return 0 if column is None else column.numel()
    language = getattr(getattr(model, 'attention', None), 'control', None)
    rules = (chooser.r_reduce + chooser.r_apply
             if getattr(language, '_compose_binary_availability', None) is not None else 0)
    first_tree = 2 + len(chooser.fragment_kinds) + rules + count('_push_menu_column')
    return first_tree, first_tree + count('_tree_menu_columns')


def rows(operators):
    """Where each row of the record lies, for a menu of ``operators``."""
    from architecture import WHEN_WIRES, WHERE_WIRES
    places = {'operators': slice(0, operators)}
    places.update((name, operators + index) for index, name in enumerate(LOOP_ROWS))
    start = operators + len(LOOP_ROWS)
    places['now'] = slice(start, start + WHEN_WIRES)
    start = places['now'].stop + WHERE_WIRES
    places['stroke'] = slice(start, start + WHERE_WIRES)
    places['motor_fill'] = places['stroke'].stop + SPARE
    return places


def width(operators):
    return rows(operators)['motor_fill'] + 1


class MotorJunctions(NamedTuple):
    """A single opaque post-symbolic command."""
    value: torch.Tensor
    gain: torch.Tensor
    where: torch.Tensor
    pressure: torch.Tensor

    def feedback(self, accepted):
        strength = self.gain * self.pressure[:, None]
        signal = torch.cat((self.where, self.pressure[:, None], strength), 1)
        return torch.where(accepted[:, None], signal, 0.).detach()


def last_stroke(canvas):
    """The place of the last stroke on the motor canvas ``[B, WHERE_WIRES]``,
    which motor cortex holds with each stroke (``MotorCortex.paint_canvas``):
    zero for a row that has painted none."""
    _, _, where, count = canvas
    index = (count - 1).clamp_min(0)[:, None, None].expand(-1, 1, where.shape[-1])
    return where.gather(1, index)[:, 0] * (count > 0)[:, None].to(where)


def record(drawn, failed, *, words_left, unit_pending, motor_room, now, stroke=None, motor_fill=None):
    """The record ``[B, width(operators)]`` from its parts: ``drawn``
    ``[B, operators]``, the operator each row drew (no row lit before its
    first round); ``failed`` and the loop's state now, each ``[B]``;
    ``now``, the clock's code ``[WHEN_WIRES]``, the same for every row;
    ``stroke`` (:func:`last_stroke`), silent where the path carries none.
    The last row holds the fraction of the motor canvas written so far.
    Every row is detached and lies in 0 to 1."""
    from architecture import WHERE_WIRES
    dtype = now.dtype if now.is_floating_point() else torch.float32
    like = dict(device=drawn.device, dtype=dtype)
    batch = len(drawn)

    def held(value, wires):
        if value is None:
            return torch.zeros((batch, wires), **like)
        return value.detach().to(**like).clamp(0, 1)
    loop = torch.stack((failed, words_left, unit_pending, motor_room), -1)
    return torch.cat((drawn.detach().to(**like), loop.detach().to(**like),
                      now.detach().to(**like).clamp(0, 1).expand(batch, -1),
                      held(None, WHERE_WIRES), held(stroke, WHERE_WIRES), held(None, SPARE),
                      held(motor_fill, 1)), -1)


def last_round(rounds, *, words_left, unit_pending, motor_room, now, stroke=None, motor_fill=None):
    """The record as a round finds it: what the last round drew and whether
    it ran, from ``rounds`` (``ComposeRounds``), and the rest as
    :func:`record` takes it. Before a row's first round no operator's row
    is lit."""
    history = rounds.history
    operators = history.logits.shape[-1]
    last = (rounds.turn - 1).clamp_min(0).reshape(1)
    began = rounds.turn > 0
    action = torch.where(began, history.action.index_select(0, last)[0], -1)
    failed = history.failed.index_select(0, last)[0] & began
    drawn = torch.arange(operators, device=action.device)[None] == action[:, None]
    stages = getattr(rounds, 'stages', None)
    if stages is not None:
        actions = stages.actions.index_select(0, last)[0]
        drawn = (torch.arange(operators, device=action.device) == actions[..., None]).any(1) & began
        failed = stages.failed.index_select(0, last)[0].any(-1) & began
    return record(drawn, failed, words_left=words_left, unit_pending=unit_pending, motor_room=motor_room,
                  now=now.to(history.probability.dtype), stroke=stroke, motor_fill=motor_fill)


def widened(weight, own):
    """A projection of proprioception's rows ``[width, seats]`` saved at
    another count of seats, on :data:`SEATS`: the record's columns keep
    their places, those of the ``own`` percepts Attention wrote then go,
    and the new columns start at zero."""
    seats = weight.shape[1]
    if seats == SEATS:
        return weight
    own = min(int(own), seats, SEATS)
    kept = min(seats, SEATS) - own
    wide = weight.new_zeros((weight.shape[0], SEATS))
    wide[:, :kept] = weight[:, :kept]
    return wide


def adopt_checkpoint(state, operators):
    """Bring a saved model's readers of proprioception to the present rows,
    in ``state`` (a state dict, changed in place), for a menu of
    ``operators``:

    - each network's projection of the rows (``proprio_proj``), saved at
      another count of seats, is :func:`widened`, and its columns on the
      seats no record had lit then (those past the now) start at zero;
    - ``look``'s weights on the present, the last columns of
      ``inputSpace.look_network.state_weight``, become its projection's
      columns on the ``now`` rows, which hold the same code;
    - ``act``'s weights on the place of its last stroke
      (``outputSpace.motor_network.stroke_proj.weight``) become its projection's
      columns on the ``stroke`` rows.

    Returns the keys it retired."""
    places = rows(operators)
    from AttentionNetwork import saved_percepts
    # Model loading rewrites the router prefix before widening. A standalone
    # migration can still receive an original, pre-Attention state dict.
    own = saved_percepts(state) or saved_percepts(state, 'attention_network.')
    for name in ('attention.network', 'attention_network',
                 'inputSpace.look_network', 'outputSpace.motor_network'):
        key = name + '.proprio_proj.weight'
        saved = state.get(key)
        if torch.is_tensor(saved) and saved.ndim == 2 and saved.shape[1] != SEATS:
            state[key] = widened(saved, own).clone()
            state[key][:, places['now'].stop:] = 0
    retired = []

    def fold(saved, target, columns):
        weight = state.pop(saved, None)
        if weight is None:
            return
        retired.append(saved)
        held = state.get(target)
        if held is None:
            held = state[target] = weight.new_zeros((weight.shape[0], SEATS))
        if held.shape[0] != weight.shape[0] or width(operators) > held.shape[1]:
            return
        held = state[target] = held.clone()
        held[:, columns] += weight[:, -(columns.stop - columns.start):].to(held)
    if torch.is_tensor(state.get('inputSpace.look_network.state_weight')):
        fold('inputSpace.look_network.state_weight', 'inputSpace.look_network.proprio_proj.weight', places['now'])
    if torch.is_tensor(state.get('outputSpace.motor_network.stroke_proj.weight')):
        fold('outputSpace.motor_network.stroke_proj.weight', 'outputSpace.motor_network.proprio_proj.weight', places['stroke'])
    return retired


def adopt_inputs(state, prefix, inputs, own):
    """Bring a saved order-zero Sigma (``state``'s keys under ``prefix``,
    changed in place) to ``inputs`` inputs, where it was saved with fewer
    seats of proprioception. The seats are the Sigma's last inputs
    (``ConceptualSpace.proprioceptive_input``): the record's keep their
    places, the ``own`` percepts Attention wrote then move with the last
    seats, which are silent, and the new seats between start unread. A read
    of an input's not-value is
    stored past the inputs' count (``SelectedSigma``), and moves with it.
    Returns whether anything was changed."""
    weight = state.get(prefix + 'candidate_weight')
    if not torch.is_tensor(weight) or weight.ndim != 2 or weight.shape[1] >= inputs:
        return False
    saved = weight.shape[1]
    grown, first_own = inputs - saved, saved - own
    for wname in ('candidate_weight', 'candidate_against'):
        w = state.get(prefix + wname)
        if not torch.is_tensor(w) or w.ndim != 2 or w.shape[1] != saved:
            continue
        wide = w.new_zeros((w.shape[0], inputs))
        wide[:, :first_own] = w[:, :first_own]
        wide[:, inputs - own:] = w[:, first_own:]
        state[prefix + wname] = wide
    for name in ('table', 'stated', 'held'):
        reads = state.get(prefix + name)
        if not torch.is_tensor(reads):
            continue
        at, negated = reads % saved, reads >= saved
        at = torch.where(at >= first_own, at + grown, at)
        state[prefix + name] = torch.where(reads >= 0, at + negated * inputs, reads)
    return True


class CarriedState(torch.nn.Module):
    """The state the model carries from step to step, which the record
    exposes: the active sentence's look history, the cognitive state as the
    last sentence's looks left it, and the
    sentence roots that each tick names. STM holds it beside its clock
    (``stm.proprioception``)."""

    def __init__(self):
        super().__init__()
        #: The active sentence's looks (:class:`Memory.STMAttendHistory`).
        self.look_history = None
        # The field's activation over symbols as the last sentence's looks
        # left it, ``[B, V, 2]`` detached (``Attends.end``), and the whole
        # :class:`CognitiveState` it is the symbols of.
        self.field_activation = None
        self.cognitive_state = None
        # A tick names one durable head per stream. Signed names use the
        # same occurrence/relation convention as the sentence-close result.
        self.register_buffer('_heads', torch.empty((0, 1), dtype=torch.long), persistent=False)

    def set_cognitive_state(self, state):
        """Hold the :class:`CognitiveState`, detached, and its symbols as
        ``field_activation``."""
        if state is None:
            self.cognitive_state = None
            self.field_activation = None
            return
        detached = state.detached()
        self.cognitive_state = detached
        self.field_activation = detached.symbols

    @property
    def _used_ticks(self):
        # Host reservation/checkpoint metadata; tensor publication and lookup
        # read the whole fixed-capacity index without asking for its count.
        return int((self._heads[:, 0] >= 0).sum())

    def reserve_heads(self, streams, additional):
        """Reserve room before a captured publication, without assigning a tick."""
        used = self._used_ticks
        width = max(self._heads.shape[1], int(streams) + 1)
        needed = used + int(additional)
        if needed > len(self._heads) or width != self._heads.shape[1]:
            capacity = max(16, 2 * used, needed) if needed > len(self._heads) else len(self._heads)
            grown = self._heads.new_full((capacity, width), -1)
            grown[:used, :self._heads.shape[1]].copy_(self._heads[:used])
            self._heads = grown

    def publish_heads(self, tick, heads):
        """Record each retained native address at its stream's tick in one merge.

        The host close may pass its list of heads and reserve here. A captured
        caller passes tensors into storage reserved at its opening boundary.
        """
        if not torch.is_tensor(heads):
            if not heads or all(head in (0, -1) for head in heads):
                return
            if not torch.is_tensor(tick) and not isinstance(tick, int):
                tick = torch.as_tensor(tick, dtype=self._heads.dtype, device='cpu')
            distinct = torch.is_tensor(tick) and tick.numel() > 1
            self.reserve_heads(len(heads), len(heads) if distinct else 1)
            heads = torch.as_tensor(heads, dtype=self._heads.dtype, device='cpu')
            if distinct and tick.device.type == 'cpu':
                # Pack independent clocks and their addresses in one transfer.
                packet = torch.stack((tick.to(heads), heads))
                tick, heads = packet.to(self._heads.device, non_blocking=True).unbind()
            else:
                heads = heads.to(self._heads.device, non_blocking=True)
        if heads.ndim != 1:
            raise ValueError('sentence heads require one name per stream')
        from TemporalHeads import publish
        # A scalar fill needs no separate host upload beside the head vector.
        if isinstance(tick, int):
            tick = self._heads.new_full((), tick)
        elif torch.is_tensor(tick):
            tick = tick.to(self._heads)
        else:
            tick = torch.as_tensor(tick, dtype=self._heads.dtype, device=self._heads.device)
        self._heads.copy_(publish(self._heads, tick, heads.to(self._heads)))

    def root_at(self, stream, tick):
        """Look up stream/tick coordinates; a missing root has address -1."""
        streams, ticks = torch.broadcast_tensors(torch.as_tensor(stream, device=self._heads.device),
                                                 torch.as_tensor(tick, device=self._heads.device))
        rows = self._heads
        if not len(rows) or rows.shape[1] == 1:
            return torch.full_like(ticks, -1, dtype=torch.long)
        keys = torch.where(rows[:, 0] >= 0, rows[:, 0], torch.iinfo(rows.dtype).max)
        at = torch.searchsorted(keys, ticks.contiguous()).clamp_max(len(rows) - 1)
        valid = (rows[at, 0] == ticks) & (ticks >= 0) & (streams >= 0) & (streams < rows.shape[1] - 1)
        value = rows[at, (streams + 1).clamp(1, rows.shape[1] - 1)]
        return torch.where(valid, value, -1)

    def forget_heads(self, kept, *, relations):
        """Release temporal references before a forgotten seat can be reused."""
        if not self._used_ticks:
            return
        rows = self._heads[:self._used_ticks]
        heads = rows[:, 1:]
        relevant = heads > 0 if relations else heads < -1
        addresses = heads if relations else -heads - 2
        heads.masked_fill_(relevant & ~torch.isin(addresses, kept.to(heads)), -1)
        remaining = rows[(heads != -1).any(1)]
        self._heads.fill_(-1)
        self._heads[:len(remaining)].copy_(remaining)

    def get_extra_state(self):
        return self._heads[:self._used_ticks].detach().clone()

    def set_extra_state(self, rows):
        if (not torch.is_tensor(rows) or rows.dtype != torch.long or rows.ndim != 2 or not rows.shape[1]
                or (len(rows) and (rows.shape[1] < 2 or bool((rows[:, 0] < 0).any())
                    or bool((rows[1:, 0] <= rows[:-1, 0]).any()) or bool((rows[:, 1:] == 0).any())))):
            raise ValueError('invalid per-stream sentence root index')
        self._heads = rows.detach().to(self._heads.device, copy=True)

    def _load_from_state_dict(self, state, prefix, *args, **kwargs):
        state.setdefault(prefix + '_extra_state', self._heads.new_empty(0, 1))
        super()._load_from_state_dict(state, prefix, *args, **kwargs)

    def begin_looks(self, present, occurrences=None, *, like):
        """Open a sentence's looks in the rows ``present``: an empty history
        in the dtype of ``like``."""
        from Memory import STMAttendHistory
        self.look_history = STMAttendHistory.empty(like, present, occurrences)


def where_after(spans, index, previous):
    """The span ``[B, 2]`` of the occurrence ``index`` each row looked at,
    and ``previous`` in a row that looked at none (``-1``)."""
    stream = torch.arange(len(index), device=index.device)
    selected = spans[stream, index.clamp_min(0)]
    return torch.where(index[:, None] >= 0, selected, previous)


def control_phase(live, accepted, words_left, pending, canvas):
    """Independent phase coordinates before issuing the next command."""
    unseen = words_left & ~(live & accepted).any(-1)
    painted = torch.zeros_like(unseen) if canvas is None else canvas[3] > 0
    return torch.stack((unseen, pending, painted), -1)
