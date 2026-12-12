"""Proprioception: the model's sense of its own activity.

A simple record of the previous mental state (Alec, 2026-12-11), one value
from 0 to 1 on each of its rows. The record of the last round is read from
the rounds the loop already keeps (:class:`Attention.RoundHistory`) and from
the loop's state as it stands, so it is no second copy of either: one row
for each operator on the menu, lit for the one that was drawn, and then the
rows of :data:`LOOP_ROWS`. Each round replaces the last, and no row carries
a gradient.

The record is part of the field Attention reads: it takes reserved rows of
the cognitive state after the concepts' (:meth:`CognitiveState.with_proprioception`),
:data:`SEATS` of them, each row's presence on its for lane.

The rows of Attention's own percepts, the now, and the range of places
(``WhereRegistry``) with its Π are not built yet
(doc/plans/2026-12-11-time-proprioception-and-implicit-raising.md).
"""
import torch
import torch.nn.functional as F

#: The rows of the field kept for the record. A menu and the loop's rows
#: must fit them.
SEATS = 128


def seated(record):
    """The record ``[B, R]`` on its seats ``[B, SEATS, 2]``: presence on
    the for lane, nothing against, and the seats past the record silent."""
    if record.shape[-1] > SEATS:
        raise ValueError(f'proprioception has {SEATS} rows; the record needs {record.shape[-1]}')
    presence = F.pad(record, (0, SEATS - record.shape[-1]))
    return torch.stack((presence, torch.zeros_like(presence)), -1)

#: The rows after the operators' own: the chosen operator did not run;
#: words are left unread; a unit was looked at and is not yet enqueued;
#: there is room for a stroke.
LOOP_ROWS = ('did_not_run', 'words_left', 'unit_pending', 'motor_room')


def rows(operators):
    """Where each row of the record lies, for a menu of ``operators``."""
    places = {'operators': slice(0, operators)}
    places.update((name, operators + index) for index, name in enumerate(LOOP_ROWS))
    return places


def width(operators):
    return operators + len(LOOP_ROWS)


def last_round(rounds, *, words_left, unit_pending, motor_room):
    """The record ``[B, operators + 4]`` as a round finds it: what the last
    round drew and whether it ran, from ``rounds`` (``ComposeRounds``), and
    the loop's state now, each ``[B]``. Before a row's first round no
    operator's row is lit."""
    history = rounds.history
    operators = history.logits.shape[-1]
    last = (rounds.turn - 1).clamp_min(0).reshape(1)
    began = rounds.turn > 0
    action = torch.where(began, history.action.index_select(0, last)[0], -1)
    failed = history.failed.index_select(0, last)[0] & began
    drawn = torch.arange(operators, device=action.device)[None] == action[:, None]
    record = torch.cat((drawn, torch.stack((failed, words_left, unit_pending, motor_room), -1)), -1)
    return record.detach().to(history.probability.dtype)
