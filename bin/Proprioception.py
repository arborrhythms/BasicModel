"""Proprioception: the model's sense of its own activity.

A simple record of the previous mental state (Alec, 2026-12-11), one value
from 0 to 1 on each of its rows. The record of the last round is read from
the rounds the loop already keeps (:class:`Attention.RoundHistory`) and from
the loop's state as it stands, so it is no second copy of either: one row
for each operator on the menu, lit for the one that was drawn, then the
rows of :data:`LOOP_ROWS`, and then the now: the present of the clock in
the encoder's own code (``Memory.ModelState.when_code``), a row to each of
its wires. Each round replaces the last, and no row carries a gradient.

The record is part of the field Attention reads: it takes reserved rows of
the cognitive state after the concepts' (:meth:`CognitiveState.with_proprioception`),
:data:`SEATS` of them, each row's presence on its for lane.

The last :data:`OWN` rows are Attention's own percepts: what it wrote at
the last round (``AttentionNetwork.percepts``, the sigmoid of a linear head
on its hidden state), carried with the record on ``ComposeRounds.seats``. They are its
working memory, and unlike the record they carry a gradient.

The rows have a range of places of their own (``WhereRegistry``,
``'proprioception'``). No input feeds them, and no look selects them:
the order-zero Sigma has an input for each
(``ConceptualSpace.proprioceptive_input``), given at every look after
the opening, so a concept of order zero holds an entry on one as on a
percept's row (doc/plans/2026-12-11-time-proprioception-and-implicit-raising.md).
"""
import torch
import torch.nn.functional as F

#: The rows of the field kept for the record. A menu and the loop's rows
#: must fit them.
SEATS = 128


#: Attention's own percepts, the last rows of the seats
#: (``architecture.attentionPercepts``).
from util import TheXMLConfig
OWN = int(TheXMLConfig.get('architecture.attentionPercepts'))


def seated(record, own=None):
    """The record ``[B, R]`` on its seats ``[B, SEATS, 2]``: presence on
    the for lane, nothing against, and the seats past the record silent.
    ``own`` ``[B, OWN]``, Attention's own percepts, takes the last rows."""
    room = SEATS - OWN
    if record.shape[-1] > room:
        raise ValueError(f'proprioception has {room} rows for its record; the record needs {record.shape[-1]}')
    presence = F.pad(record, (0, SEATS - record.shape[-1]))
    if own is not None:
        presence = torch.cat((presence[:, :room], own.to(presence)), -1)
    return torch.stack((presence, torch.zeros_like(presence)), -1)

#: The rows after the operators' own: the chosen operator did not run;
#: words are left unread; a unit was looked at and is not yet enqueued;
#: there is room for a stroke.
LOOP_ROWS = ('did_not_run', 'words_left', 'unit_pending', 'motor_room')


def rows(operators):
    """Where each row of the record lies, for a menu of ``operators``."""
    from architecture import WHEN_WIRES
    places = {'operators': slice(0, operators)}
    places.update((name, operators + index) for index, name in enumerate(LOOP_ROWS))
    start = operators + len(LOOP_ROWS)
    places['now'] = slice(start, start + WHEN_WIRES)
    return places


def width(operators):
    from architecture import WHEN_WIRES
    return operators + len(LOOP_ROWS) + WHEN_WIRES


def last_round(rounds, *, words_left, unit_pending, motor_room, now):
    """The record ``[B, width(operators)]`` as a round finds it: what the
    last round drew and whether it ran, from ``rounds`` (``ComposeRounds``);
    the loop's state now, each ``[B]``; and ``now``, the clock's code
    ``[WHEN_WIRES]``, the same for every row. Before a row's first round
    no operator's row is lit."""
    history = rounds.history
    operators = history.logits.shape[-1]
    last = (rounds.turn - 1).clamp_min(0).reshape(1)
    began = rounds.turn > 0
    action = torch.where(began, history.action.index_select(0, last)[0], -1)
    failed = history.failed.index_select(0, last)[0] & began
    drawn = torch.arange(operators, device=action.device)[None] == action[:, None]
    dtype = history.probability.dtype
    record = torch.cat((drawn, torch.stack((failed, words_left, unit_pending, motor_room), -1)), -1)
    present = now.detach().to(device=record.device, dtype=dtype).clamp(0, 1).expand(len(record), -1)
    return torch.cat((record.detach().to(dtype), present), -1)
