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
- the place last attended (``CarriedState.last_where``) in the where code
  of its two occupied endpoints (:func:`where_code`), a row to each wire.
  With the now it is what ``look`` reads of its own last look;
- the place of the last stroke, as motor cortex holds it with the stroke
  (:func:`last_stroke`), a row to each wire;
- the rows of :data:`LOOK_ROWS`, the look history in two values
  (:func:`looks`);
- the fraction of the motor canvas that contains strokes.

Each round replaces the last, and no row carries a gradient.

The record is part of the field Attention reads: it takes reserved rows of
the cognitive state after the concepts' (:meth:`CognitiveState.with_proprioception`),
:data:`SEATS` of them, each row's presence on its for lane. Attention,
``look`` and ``act`` read the same rows, one value each, through the
round's shared encoding (``LookNetwork.Encoded.proprio``).

The last rows are Attention's own percepts: what it wrote at the last
round (``AttentionNetwork.percepts``, the sigmoid of a linear head on its
hidden state), carried with the record on ``ComposeRounds.seats``. How many
there are is the width of that head (``AttentionNetwork.own``, from
``architecture.attentionPercepts`` when the network is built), and every
reader takes the count from the network or from the tensor it is handed.
They are its working memory, and unlike the record they carry a gradient.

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

#: The rows of the field kept for the record and Attention's own percepts.
#: A menu, the loop's rows and the carried state must fit them.
SEATS = 256

#: The rows after the operators' own: the chosen operator did not run;
#: words are left unread; a unit was looked at and is not yet enqueued;
#: there is room for a stroke.
LOOP_ROWS = ('did_not_run', 'words_left', 'unit_pending', 'motor_room')

#: The look history in two rows: the last look found an occurrence; and the
#: share of the sentence's looks that have found one.
LOOK_ROWS = ('look_found', 'looks_found')


def sources(operators, own):
    """Nominal addresses. The loop reports operator, status, clock,
    attended place, stroke, look history and fill. Attention writes the
    trailing private rows. Unused seats carry zero on the same [0,1] scale.
    """
    if width(operators) + own > SEATS:
        raise ValueError("proprioceptive sources overlap")
    return dict(rows(operators), attention=slice(SEATS - own, SEATS))


def seated(record, own):
    """The record ``[B, R]`` on its seats ``[B, SEATS, 2]``: presence on
    the for lane, nothing against, and the seats past the record silent.
    ``own`` ``[B, n]``, Attention's own percepts, takes the last ``n``
    rows; the record has the rows before them."""
    room = SEATS - own.shape[-1]
    if room < 0 or record.shape[-1] > room:
        raise ValueError(f'proprioception has {room} rows for its record; the record needs {record.shape[-1]}')
    presence = torch.cat((F.pad(record, (0, room - record.shape[-1])), own.to(record)), -1)
    return torch.stack((presence, torch.zeros_like(presence)), -1)


def operator_slots(model, chooser):
    """Tree offset and total action columns in a round's proprioceptive record."""
    def count(name):
        column = getattr(chooser, name, None)
        return 0 if column is None else column.numel()
    language = getattr(model, 'languageSpace', None)
    rules = (chooser.r_reduce + chooser.r_apply
             if getattr(language, '_compose_binary_availability', None) is not None else 0)
    first_tree = 2 + len(chooser.fragment_kinds) + rules + count('_push_menu_column')
    reverse = count('_reverse_menu_columns') if getattr(model, 'round_reverse_rules', False) else 0
    return first_tree, first_tree + count('_tree_menu_columns') + reverse


def rows(operators):
    """Where each row of the record lies, for a menu of ``operators``."""
    from architecture import WHEN_WIRES, WHERE_WIRES
    places = {'operators': slice(0, operators)}
    places.update((name, operators + index) for index, name in enumerate(LOOP_ROWS))
    start = operators + len(LOOP_ROWS)
    for name, wires in (('now', WHEN_WIRES), ('where', WHERE_WIRES), ('stroke', WHERE_WIRES)):
        places[name] = slice(start, start + wires)
        start += wires
    places.update((name, start + index) for index, name in enumerate(LOOK_ROWS))
    places['motor_fill'] = start + len(LOOK_ROWS)
    return places


def width(operators):
    from architecture import WHEN_WIRES, WHERE_WIRES
    return operators + len(LOOP_ROWS) + WHEN_WIRES + 2 * WHERE_WIRES + len(LOOK_ROWS) + 1


def attended_where(seats, operators, blink=None):
    """Both endpoints of the last accepted span in the incoming record.

    A movable blink column is packed after the public record. All other
    operator columns precede the clock and spatial channels.
    """
    return seats[:, rows(operators - int(blink is not None))['where']]


def where_code(registry, where):
    """A place attended ``where`` ``[B, 2]`` (a span of registry addresses,
    ``-1`` none) in the 2-place where code ``[B, WHERE_WIRES]``: its two
    occupied endpoints, which locate even a percept of many bytes. A row
    that has attended no place reads nothing."""
    return registry.span_band(where).detach()


class MotorJunctions(NamedTuple):
    """Bottom motor activity addressed in the native basic percept inventory."""
    ids: torch.Tensor
    activity: torch.Tensor
    where: torch.Tensor
    pressure: torch.Tensor

    def feedback(self, accepted, capacity):
        """Feed back the place, strongest articulated row and emitted strength."""
        peak, at = self.activity.max(1, keepdim=True)
        address = self.ids.gather(1, at)
        strength = (peak * self.pressure[:, None]).clamp(0., 1.)
        signal = torch.cat((self.where, (address + 1).to(strength) / max(1, capacity), strength), 1)
        return torch.where(accepted[:, None], signal, 0.).detach()


def last_stroke(canvas):
    """The place of the last stroke on the motor canvas ``[B, WHERE_WIRES]``,
    which motor cortex holds with each stroke (``MotorCortex.paint_canvas``):
    zero for a row that has painted none."""
    _, _, where, count = canvas
    index = (count - 1).clamp_min(0)[:, None, None].expand(-1, 1, where.shape[-1])
    return where.gather(1, index)[:, 0] * (count > 0)[:, None].to(where)


def looks(occurrences):
    """The look history (:class:`Attention.LookHistory`) in the two values
    of :data:`LOOK_ROWS`, ``[B, 2]``: the history holds an occurrence for
    each look, a column to a look, and these are what a chooser can use of
    it at a fixed width."""
    found = occurrences.actions >= 0
    if not found.shape[1]:
        return found.new_zeros((len(found), len(LOOK_ROWS)), dtype=torch.float32)
    last = (occurrences.turn - 1).clamp_min(0).reshape(1, 1).expand(len(found), 1)
    latest = found.gather(1, last)[:, 0] & (occurrences.turn > 0)
    return torch.stack((latest.float(), found.float().mean(-1)), -1)


def record(drawn, failed, *, words_left, unit_pending, motor_room, now, where=None, stroke=None, looked=None, motor_fill=None):
    """The record ``[B, width(operators)]`` from its parts: ``drawn``
    ``[B, operators]``, the operator each row drew (no row lit before its
    first round); ``failed`` and the loop's state now, each ``[B]``;
    ``now``, the clock's code ``[WHEN_WIRES]``, the same for every row;
    ``where`` (:func:`where_code`), ``stroke`` (:func:`last_stroke`) and
    ``looked`` (:func:`looks`), each silent where the path carries none.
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
                      held(where, WHERE_WIRES), held(stroke, WHERE_WIRES), held(looked, len(LOOK_ROWS)),
                      held(motor_fill, 1)), -1)


def last_round(rounds, *, words_left, unit_pending, motor_room, now, where=None, stroke=None, looked=None, motor_fill=None):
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
                  now=now.to(history.probability.dtype), where=where, stroke=stroke, looked=looked,
                  motor_fill=motor_fill)


def widened(weight, own):
    """A projection of proprioception's rows ``[width, seats]`` saved at
    another count of seats, on :data:`SEATS`: the record's columns keep
    their places from the first, Attention's ``own`` percepts theirs from
    the last, and the columns between start at zero."""
    seats = weight.shape[1]
    if seats == SEATS:
        return weight
    own = min(int(own), seats, SEATS)
    kept = min(seats, SEATS) - own
    wide = weight.new_zeros((weight.shape[0], SEATS))
    wide[:, :kept] = weight[:, :kept]
    if own:
        wide[:, SEATS - own:] = weight[:, seats - own:]
    return wide


def adopt_checkpoint(state, operators, own):
    """Bring a saved model's readers of proprioception to the present rows,
    in ``state`` (a state dict, changed in place), for a menu of
    ``operators`` and ``own`` percepts of Attention:

    - each network's projection of the rows (``proprio_proj``), saved at
      another count of seats, is :func:`widened`, and its columns on the
      seats no record had lit then (those past the now) start at zero;
    - ``look``'s weights on the place of its last look and on the present
      (``inputSpace.look_network.state_weight``) become its projection's columns on
      the ``where`` and ``now`` rows, which hold the same codes;
    - ``act``'s weights on the place of its last stroke
      (``outputSpace.motor_network.stroke_proj.weight``) become its projection's
      columns on the ``stroke`` rows.

    Returns the keys it retired."""
    places = rows(operators)
    # Own percepts are right aligned. Newly exposed wires are silent
    # on existing readers, including the first Pi of the sensory gate.
    saved = state.get('attention_network.write.weight')
    if saved is not None and saved.size(0) != own:
        old = saved.size(0)
        for suffix in ('weight', 'bias'):
            key = 'attention_network.write.' + suffix
            if key in state:
                src = state[key]
                dst = src.new_zeros((own, *src.shape[1:]))
                dst[-min(old, own):] = src[-min(old, own):]
                state[key] = dst
    for name in ('attention_network', 'inputSpace.look_network', 'outputSpace.motor_network'):
        key = name + '.proprio_proj.weight'
        saved = state.get(key)
        if torch.is_tensor(saved) and saved.ndim == 2 and saved.shape[1] != SEATS:
            state[key] = widened(saved, own).clone()
            state[key][:, places['now'].stop:SEATS - own] = 0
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
        at = 0
        for place in columns:
            wires = place.stop - place.start
            held[:, place] += weight[:, at:at + wires].to(held)
            at += wires
    if torch.is_tensor(state.get('inputSpace.look_network.state_weight')):
        fold('inputSpace.look_network.state_weight', 'inputSpace.look_network.proprio_proj.weight', (places['where'], places['now']))
    if torch.is_tensor(state.get('outputSpace.motor_network.stroke_proj.weight')):
        fold('outputSpace.motor_network.stroke_proj.weight', 'outputSpace.motor_network.proprio_proj.weight', (places['stroke'],))
    return retired


def adopt_inputs(state, prefix, inputs, own):
    """Bring a saved order-zero Sigma (``state``'s keys under ``prefix``,
    changed in place) to ``inputs`` inputs, where it was saved with fewer
    seats of proprioception. The seats are the Sigma's last inputs
    (``ConceptualSpace.proprioceptive_input``): the record's keep their
    places, Attention's ``own`` percepts move with the last seats, and the
    new seats between start unread. A read of an input's not-value is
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
    exposes: the place last attended, the active sentence's look history,
    the cognitive state as the last sentence's looks left it, and the
    sentence roots that each tick names. STM holds it beside its clock
    (``stm.proprioception``)."""

    def __init__(self):
        super().__init__()
        #: The span last attended ``[B, 2]`` (registry addresses, ``-1``
        #: none); the record gives it in the where code (:func:`where_code`).
        self.last_where = None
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
            additional = len(heads) if torch.is_tensor(tick) and tick.ndim else 1
            self.reserve_heads(len(heads), additional)
            heads = self._heads.new_tensor(heads)
        if heads.ndim != 1:
            raise ValueError('sentence heads require one name per stream')
        from TemporalHeads import publish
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

    def begin_looks(self, spans, present, occurrences=None, *, like):
        """Open a sentence's looks: an empty history in the dtype of
        ``like``, and no place attended in the rows ``present``."""
        from Memory import STMAttendHistory
        self.look_history = STMAttendHistory.empty(like, present, occurrences)
        empty = spans.new_full((len(spans), 2), -1)
        if self.last_where is None or self.last_where.shape != empty.shape:
            self.last_where = empty
        else:
            self.last_where = torch.where(present[:, None], empty, self.last_where.to(empty))

    @staticmethod
    def where_after(spans, index, previous):
        stream = torch.arange(len(index), device=index.device)
        selected = spans[stream, index.clamp_min(0)]
        return torch.where(index[:, None] >= 0, selected, previous)

    def observe(self, spans, index):
        self.last_where = self.where_after(spans, index, self.last_where)

    def observe_look(self, spans, index, previous):
        """Advance the look's location, carried explicitly in a tensor loop."""
        if torch.compiler.is_compiling():
            return self.where_after(spans, index, previous)
        self.last_where = previous
        self.observe(spans, index)
        return self.last_where


def control_phase(live, accepted, words_left, pending, canvas):
    """Independent phase coordinates before issuing the next command."""
    unseen = words_left & ~(live & accepted).any(-1)
    painted = torch.zeros_like(unseen) if canvas is None else canvas[3] > 0
    return torch.stack((unseen, pending, painted), -1)
