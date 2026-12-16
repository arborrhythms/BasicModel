"""Quarantined host-side reference ledger backing legacy ``ReferenceClose`` and ``FamiliarTier``.

Runtime ``bind()`` / ``apply()`` / ``dequeue()`` paths use
:class:`TemporaryPools.BindSymbolLinks` (``mtm.bind_links``) directly on device;
this module isolates the legacy host-dict ledger (``entries``, ``names``,
``pending`` and close/access clocks) away from ``MediumTermMemory``.
"""

from __future__ import annotations

import collections
import collections.abc
import copy
import math
from dataclasses import dataclass, field, replace
from typing import NamedTuple

import torch
from torch import nn

from architecture import WHERE_WIRES

SYMBOL = 2
NULL_CONCEPT = torch.iinfo(torch.int64).max
_MISSING = object()


def _snapshot_tensor(value, *, detach=True, cpu=False):
    value = value.detach() if detach else value
    if cpu:
        value = value.cpu()
    return value.clone()


@dataclass(frozen=True)
class Name:
    token: tuple
    reading: int | None


@dataclass(frozen=True)
class Event:
    occurrence: tuple
    verb: int
    role: int
    when: int
    before: torch.Tensor | None = None
    basis: torch.Tensor | int | None = None
    taught: bool = False
    modifiers: tuple = ()
    modal_taught: bool = False
    case_value: torch.Tensor | None = None
    verb_meaning: torch.Tensor | None = None


class Timeline(NamedTuple):
    events: tuple


@dataclass(frozen=True)
class Token:
    occurrences: tuple
    kind: int | None
    count: int
    when: int
    timelines: tuple
    native: int | None = None
    pending: bool = False
    symbol: int | None = None
    transient: int | None = None
    where: torch.Tensor | None = None
    order: int | None = None
    support: dict = field(default_factory=dict)
    mass: float = 0.
    readings: tuple = ()
    refinement: dict = field(default_factory=dict)

    @property
    def events(self):
        return self.timelines[0].events

    def with_actual(self, *, events=None, **metadata):
        actual = Timeline(self.events if events is None else events)
        return replace(self, timelines=(actual, *self.timelines[1:]), **metadata)


class _StreamClockTensorMap(collections.abc.MutableMapping):
    """Preallocated tensor-backed map from stream key (None or non-neg int) to close tick."""

    def __init__(self, max_streams=64):
        size = int(max_streams) + 1
        self._values = torch.zeros(size, dtype=torch.long, device='cpu')
        self._present = torch.zeros(size, dtype=torch.bool, device='cpu')
        self._py_values = [0] * size
        self._py_present = [False] * size
        self._count = 0

    def _slot(self, key, *, grow=False):
        if key is None:
            return 0
        if isinstance(key, bool) or not isinstance(key, int) or key < 0:
            raise KeyError(key)
        idx = int(key) + 1
        if idx >= self._values.shape[0]:
            if not grow:
                return None
            old_size = self._values.shape[0]
            new_size = max(idx + 1, old_size * 2)
            nv = torch.zeros(new_size, dtype=torch.long, device=self._values.device)
            np_ = torch.zeros(new_size, dtype=torch.bool, device=self._present.device)
            nv[:old_size].copy_(self._values)
            np_[:old_size].copy_(self._present)
            self._values, self._present = nv, np_
            extra = new_size - old_size
            self._py_values.extend([0] * extra)
            self._py_present.extend([False] * extra)
        return idx

    def __contains__(self, key):
        try:
            idx = self._slot(key)
        except KeyError:
            return False
        return idx is not None and self._py_present[idx]

    def get(self, key, default=None):
        try:
            idx = self._slot(key)
        except KeyError:
            return default
        if idx is None or not self._py_present[idx]:
            return default
        return self._py_values[idx]

    def __getitem__(self, key):
        idx = self._slot(key)
        if idx is None or not self._py_present[idx]:
            raise KeyError(key)
        return self._py_values[idx]

    def __setitem__(self, key, value):
        idx = self._slot(key, grow=True)
        iv = int(value)
        if not self._py_present[idx]:
            self._count += 1
        self._py_present[idx] = True
        self._py_values[idx] = iv
        self._values[idx] = iv
        self._present[idx] = True

    def __delitem__(self, key):
        idx = self._slot(key)
        if idx is None or not self._py_present[idx]:
            raise KeyError(key)
        self._count -= 1
        self._py_present[idx] = False
        self._py_values[idx] = 0
        self._present[idx] = False
        self._values[idx] = 0

    def __iter__(self):
        for idx, present in enumerate(self._py_present):
            if present:
                yield None if idx == 0 else idx - 1

    def __len__(self):
        return self._count

    def __bool__(self):
        return self._count > 0

    def replace(self, mapping):
        self._present.zero_()
        self._values.zero_()
        size = len(self._py_present)
        self._py_present = [False] * size
        self._py_values = [0] * size
        self._count = 0
        if mapping:
            for k, v in dict(mapping).items():
                self[k] = v

    def __eq__(self, other):
        if not isinstance(other, collections.abc.Mapping):
            return NotImplemented
        return len(self) == len(other) and all(k in other and self[k] == other[k] for k in self)

    def copy(self):
        return dict(self.items())


class _AccessRowView(collections.abc.MutableMapping):
    """Row view of stream -> last-access tick backed by `_AccessClockTensorMap` tensors."""

    def __init__(self, parent, row):
        self._parent = parent
        self._row = row
        self._order = []
        self._py_values = {}

    def __contains__(self, stream):
        return stream in self._py_values

    def get(self, stream, default=None):
        return self._py_values.get(stream, default)

    def __getitem__(self, stream):
        return self._py_values[stream]

    def __setitem__(self, stream, value):
        col = self._parent._col(stream, grow=True)
        iv = int(value)
        if stream not in self._py_values:
            self._order.append(stream)
        self._py_values[stream] = iv
        self._parent._ticks[self._row, col] = iv
        self._parent._present[self._row, col] = True

    def __delitem__(self, stream):
        if stream not in self._py_values:
            raise KeyError(stream)
        col = self._parent._col(stream)
        del self._py_values[stream]
        self._order.remove(stream)
        if col is not None:
            self._parent._present[self._row, col] = False
            self._parent._ticks[self._row, col] = 0

    def __iter__(self):
        return iter(list(self._order))

    def __reversed__(self):
        return reversed(self._order)

    def __len__(self):
        return len(self._py_values)

    def __bool__(self):
        return bool(self._py_values)

    def clear(self):
        self._py_values.clear()
        self._order.clear()
        self._parent._present[self._row].zero_()
        self._parent._ticks[self._row].zero_()

    def copy(self):
        return dict(self._py_values)

    def __eq__(self, other):
        if not isinstance(other, collections.abc.Mapping):
            return NotImplemented
        return self._py_values == other


class _AccessClockTensorMap(collections.abc.MutableMapping):
    """Preallocated tensor-backed map from MTM token key -> {stream: last-access tick}."""

    def __init__(self, capacity=64, max_streams=64):
        cap = max(1, int(capacity))
        width = int(max_streams) + 1
        self._ticks = torch.zeros((cap, width), dtype=torch.long, device='cpu')
        self._present = torch.zeros((cap, width), dtype=torch.bool, device='cpu')
        self._key_to_row = {}
        self._rows = {}
        self._free_rows = list(range(cap - 1, -1, -1))

    def _col(self, stream, *, grow=False):
        if stream is None:
            return 0
        if isinstance(stream, bool) or not isinstance(stream, int) or stream < 0:
            raise KeyError(stream)
        idx = int(stream) + 1
        old_w = self._ticks.shape[1]
        if idx >= old_w:
            if not grow:
                return None
            new_w = max(idx + 1, old_w * 2)
            rows = self._ticks.shape[0]
            nt = torch.zeros((rows, new_w), dtype=torch.long, device=self._ticks.device)
            np_ = torch.zeros((rows, new_w), dtype=torch.bool, device=self._present.device)
            nt[:, :old_w].copy_(self._ticks)
            np_[:, :old_w].copy_(self._present)
            self._ticks, self._present = nt, np_
        return idx

    def _alloc_row(self):
        if not self._free_rows:
            old_cap, width = self._ticks.shape
            new_cap = old_cap * 2
            nt = torch.zeros((new_cap, width), dtype=torch.long, device=self._ticks.device)
            np_ = torch.zeros((new_cap, width), dtype=torch.bool, device=self._present.device)
            nt[:old_cap].copy_(self._ticks)
            np_[:old_cap].copy_(self._present)
            self._ticks, self._present = nt, np_
            self._free_rows.extend(range(new_cap - 1, old_cap - 1, -1))
        return self._free_rows.pop()

    def __contains__(self, key):
        return key in self._rows

    def get(self, key, default=None):
        row = self._rows.get(key)
        return default if row is None else row

    def __getitem__(self, key):
        return self._rows[key]

    def __setitem__(self, key, value):
        if not isinstance(value, collections.abc.Mapping):
            raise TypeError('MTM accesses entry must be a mapping')
        view = self._rows.get(key)
        if view is None:
            row = self._alloc_row()
            self._key_to_row[key] = row
            view = _AccessRowView(self, row)
            self._rows[key] = view
        else:
            view.clear()
        for stream, tick in value.items():
            view[stream] = tick

    def setdefault(self, key, default=None):
        view = self._rows.get(key)
        if view is not None:
            return view
        row = self._alloc_row()
        self._key_to_row[key] = row
        view = _AccessRowView(self, row)
        self._rows[key] = view
        if default:
            for stream, tick in default.items():
                view[stream] = tick
        return view

    def __delitem__(self, key):
        row = self._key_to_row.pop(key)
        del self._rows[key]
        self._present[row].zero_()
        self._ticks[row].zero_()
        self._free_rows.append(row)

    def pop(self, key, default=_MISSING):
        view = self._rows.get(key)
        if view is None:
            if default is _MISSING:
                raise KeyError(key)
            return default
        out = view.copy()
        del self[key]
        return out

    def __iter__(self):
        return iter(list(self._rows))

    def __len__(self):
        return len(self._rows)

    def __bool__(self):
        return bool(self._rows)

    def replace(self, mapping):
        self._key_to_row.clear()
        self._rows.clear()
        cap = self._ticks.shape[0]
        self._free_rows = list(range(cap - 1, -1, -1))
        self._present.zero_()
        self._ticks.zero_()
        if mapping:
            for key, uses in dict(mapping).items():
                self[key] = uses

    def __eq__(self, other):
        if not isinstance(other, collections.abc.Mapping):
            return NotImplemented
        return len(self) == len(other) and all(k in other and self[k] == other[k] for k in self)

    def copy(self):
        return {k: v.copy() for k, v in self._rows.items()}


class ReferenceLedger(nn.Module):
    """Host ledger holding legacy reference/candidate/pending bookkeeping for ``MediumTermMemory``."""

    def __init__(self, capacity=64, horizon=16, *, n_vectors=1,
                 field_width=None, match_part=None):
        if capacity < 1:
            raise ValueError('mtmCapacity must be positive')
        if type(horizon) is not int or horizon < 1:
            raise ValueError('mtmHorizon must be positive')
        super().__init__()
        self.capacity = int(capacity)
        self.horizon = horizon
        self._close_ticks = _StreamClockTensorMap()
        self._access_clocks = _AccessClockTensorMap(capacity=self.capacity)
        self.pending_step = 0
        self.field_width = min(256, int(n_vectors)) if field_width is None else int(field_width)
        self.match_part = None if match_part is None else float(match_part)
        if (self.field_width < 1
                or (self.match_part is not None and not 0 < self.match_part <= 1)):
            raise ValueError('invalid familiar-tier construction bounds')
        self.candidate_counter = 0
        self.transient_base = int(n_vectors)
        self.register_buffer(
            'transient_ids',
            torch.arange(self.transient_base, self.transient_base + self.capacity, dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            'transient_used',
            torch.zeros(self.capacity, dtype=torch.bool),
            persistent=False,
        )
        self.entries = {}
        self.names = {}
        self.pending = {}
        self._owner = None

    @property
    def closes(self):
        return self._close_ticks

    @closes.setter
    def closes(self, value):
        self._close_ticks.replace(value)

    @property
    def accesses(self):
        return self._access_clocks

    @accesses.setter
    def accesses(self, value):
        self._access_clocks.replace(value)

    def hold_pending(self, reference, meaning):
        marks = dict(meaning.bindings)
        if not (marks.get('_open_references') or marks.get('_forward_references')
                or marks.get('_unresolved_operands')):
            return
        names = ('_open_references', '_forward_references', '_reference_sites',
                 '_bound_roles', '_bound_references', '_unresolved_operands')
        marks = {name: marks[name] for name in names if name in marks}
        if reference not in self.pending and len(self.pending) >= self.capacity:
            del self.pending[min(self.pending, key=lambda key: self.pending[key][0])]
        from Meaning import ConceptualMeaning

        def owned(value):
            flags = value.role_mask_flags()
            return ConceptualMeaning(
                value.roles.detach().clone(),
                flags, **value.metadata(),
                constituents=tuple(owned(child) for child in value.constituents),
            )

        self.pending[reference] = (self.pending_step, owned(meaning).annotated(bindings=marks))

    def pending_meaning(self, reference, value):
        pending = self.pending.get(reference)
        return value if pending is None else pending[1]

    def reserve_transients(self, active):
        """Reserve first-free seats in stream order. A miss consumes no seat."""
        free_ids, count = self.pack_free_transient_ids()
        rank = active.long().cumsum(0) - 1
        granted = active & (rank < count)
        chosen = free_ids.index_select(0, rank.clamp(0, self.capacity - 1))
        used = self.transient_used
        used.logical_or_((~used).long().cumsum(0) <= active.long().sum())
        return torch.where(granted, chosen, -1)

    def _allocate_id(self, requested=None):
        """Scalar compatibility for the closing transaction."""
        if requested is None:
            identity = int(self.reserve_transients(self.transient_used.new_ones(1))[0])
            if identity >= 0:
                return identity
        else:
            slot = int(requested) - self.transient_base
            if 0 <= slot < self.capacity and not bool(self.transient_used[slot]):
                self.transient_used[slot] = True
                return int(requested)
        raise RuntimeError('identity transient id pool exhausted or requested id already in use')

    def _release_id(self, entry):
        links = getattr(self, '_binding_roots', None)
        identity = entry.transient if entry.transient is not None else entry.symbol
        if links is not None and identity is not None:
            links.release_identity(identity)
        if entry.transient is not None:
            self.transient_used[entry.transient - self.transient_base] = False

    @staticmethod
    def _where(where, previous=None):
        if where is None:
            return torch.zeros(WHERE_WIRES) if previous is None else _snapshot_tensor(previous)
        if not torch.is_tensor(where) or where.shape != (WHERE_WIRES,):
            raise ValueError('identity where requires a place\'s finite percept coordinates')
        from Meaning import require_sentence_tensor
        require_sentence_tensor(
            torch.isfinite(where).all(),
            'identity where requires a place\'s finite percept coordinates',
        )
        return _snapshot_tensor(where)

    def promote(self, token, symbol):
        key = self.token_of(token)
        if key is None:
            raise ValueError('promotion requires a retained token')
        entry = self.entries[key]
        self._release_id(entry)
        self.entries[key] = replace(entry, symbol=int(symbol), transient=None, pending=False)
        reference = getattr(self, '_owner', None)
        owner = None if reference is None else reference()
        if owner is not None:
            owner._priming_edge_revision = None
            if entry.refinement.get('member_kind') == 'percept':
                row = owner.symbol_seat(symbol)
                for _, reference in entry.refinement['members']:
                    if reference[:1] != ('bp',):
                        raise ValueError('a percept collection requires basic percept references')
                    owner.add_concept_feature(row, 'bp', reference[1])
                return
            from MemoryPaths import membership, member
            order = entry.refinement.get('member_order')
            reentry = order is not None and owner._concept_source_order(symbol) == order
            if not reentry:
                for occurrence in entry.occurrences:
                    membership(owner, occurrence, int(symbol))
            from FamiliarTier import class_members
            alloc = owner._concept_allocator
            from ConceptHierarchy import is_class
            affected = {
                parent for occurrence in entry.occurrences
                for kind, parent in alloc.parts.wholes(member(owner._closed_clause_store(), occurrence)[0])
                if kind == SYMBOL and is_class(owner, parent)
            }
            for parent in affected:
                members = class_members(owner, parent)
                if members:
                    owner.cover_members(parent, members)

    @staticmethod
    def _value(value):
        from Meaning import require_sentence_tensor
        message = 'an identity requires one finite working value'
        if not torch.is_tensor(value) or value.ndim != 1 or not value.is_floating_point():
            raise ValueError(message)
        require_sentence_tensor(torch.isfinite(value).all(), message)
        return _snapshot_tensor(value)

    def token_of(self, occurrence):
        if occurrence in self.entries:
            return occurrence
        name = self.names.get(occurrence)
        if name is not None:
            return name.token
        if isinstance(occurrence, int):
            candidates = [key for key, entry in self.entries.items()
                          if occurrence in (entry.native, entry.symbol, entry.transient)]
            return candidates[0] if len(candidates) == 1 else None
        return next((key for key, entry in self.entries.items()
                     if any(event.occurrence == occurrence and event.role == 0
                            for timeline in entry.timelines for event in timeline.events)), None)

    def keep_access(self, reference, stream):
        """Mark an actual use at the kept close before another seat is opened."""
        key = self.token_of(reference)
        if key is not None:
            self.accesses.setdefault(key, {})[stream] = self.closes.get(stream, 0) + 1

    def _room(self, retain=()):
        if len(self.entries) >= self.capacity:
            protected = {self.token_of(reference) for reference in retain}
            latest = max(entry.when for entry in self.entries.values())

            def recency(key):
                uses = self.accesses.get(key, {})
                current = any(tick > self.closes.get(stream, 0) for stream, tick in uses.items())
                return current, max(uses.values(), default=-1), self.entries[key].when - latest

            oldest = min((key for key in self.entries if key not in protected), key=recency, default=None)
            if oldest is None:
                raise RuntimeError(f'MTM capacity {self.capacity} exhausted by pending definition operands')
            self._detach(oldest)

    def _support(self, support):
        if any(type(row) is not int or not 0 <= row < self.transient_base
               or not math.isfinite(float(weight)) or float(weight) < 0 for row, weight in support.items()):
            raise ValueError('candidate support requires nonnegative finite inventory evidence')
        return dict(sorted(((row, float(weight)) for row, weight in support.items() if weight > 0),
                           key=lambda item: (-item[1], item[0]))[:self.field_width])

    def open_candidate(self, key=None, *, order, when, value, support):
        value, support = self._value(value), self._support(support)
        if type(order) is not int or order < 0 or not support:
            raise ValueError('a candidate requires a witnessed order and support')
        expected = ('candidate', self.candidate_counter)
        if key is not None and key != expected:
            raise ValueError('candidate key must use the pool counter')
        self._room()
        self.candidate_counter += 1
        self.entries[expected] = Token(
            (), None, 1, int(when), (Timeline(()),),
            transient=self._allocate_id(), pending=True, where=self._where(None), order=order,
            support=support, mass=sum(support.values()),
        )
        return expected

    def match_candidate(self, order, value, *, value_order, support):
        from FamiliarTier import shared_part, support_order
        owner = self._owner()
        value = self._value(value)

        def proportions(reading):
            mass = sum(reading.values())
            return {row: weight / mass for row, weight in reading.items()}

        wanted = proportions(support)
        for key, entry in self.entries.items():
            if (entry.order == order and entry.symbol is None
                    and 'promoted_percept' not in entry.refinement
                    and proportions(entry.support) == wanted):
                return key
        keys = [
            key for key, entry in self.entries.items() if entry.order == order
            and support_order(owner, entry.support, entry.order) == value_order
            and entry.symbol is None and 'promoted_percept' not in entry.refinement
        ]
        if not keys:
            return None
        if self.match_part is None:
            raise ValueError('a candidate match by parthood requires conceptMatchPart')
        scored = [(shared_part(owner, value, self.value_of(key)), key) for key in keys]
        best = max(score for score, _ in scored)
        if best < self.match_part:
            return None
        keys = [key for score, key in scored if score == best]
        return keys[0] if len(keys) == 1 else None

    def update_candidate(self, key, *, when, value, support):
        entry = self.entries[key]
        if entry.order is None:
            raise ValueError('candidate update requires a candidate')
        self._value(value)
        support = self._support(support)
        if not support:
            raise ValueError('candidate update requires support')
        mass = sum(support.values())
        merged = dict(entry.support)
        for row, weight in support.items():
            merged[row] = merged.get(row, 0.) + weight
        self.entries[key] = replace(
            entry, count=entry.count + 1, when=int(when),
            mass=entry.mass + mass, support=self._support(merged),
        )
        return key

    def read_candidates(self, owner):
        """A differentiable, sparse read through the current member codes."""
        result = {}
        for key, entry in self.entries.items():
            if entry.order is not None:
                from FamiliarTier import centroid, support_order
                result[key] = centroid(
                    owner, entry.support,
                    order=support_order(owner, entry.support, entry.order),
                )
        return result

    def record_reading(self, key, stream, pair):
        """One two-lane witness per kept-close count, retained within the horizon."""
        entry = self.entries[key]
        count = self.closes.get(stream, 0) + 1
        pair = tuple(float(x) for x in pair)
        if len(pair) != 2 or any(not math.isfinite(x) or x < 0 for x in pair):
            raise ValueError('candidate reading requires two finite nonnegative lanes')
        prior = next((item[2:] for item in entry.readings if item[:2] == (stream, count)), (0., 0.))
        pair = tuple(max(a, b) for a, b in zip(pair, prior))
        retained = tuple(
            item for item in entry.readings
            if item[:2] != (stream, count)
            and self.closes.get(item[0], 0) + 1 - item[1] <= self.horizon
        )
        readings = (*retained, (stream, count, *pair))
        self.entries[key] = replace(
            entry, readings=readings,
            count=len(readings) if entry.order is not None else entry.count,
        )

    def reading_of(self, occurrence):
        name = self.names.get(occurrence)
        return None if name is None else name.reading

    def read_member(self, address, concept=None, *, live=False):
        """Read an entry and its denoted concept; MTM owns neither value."""
        reference = getattr(self, '_owner', None)
        owner = None if reference is None else reference()
        if owner is None:
            raise ValueError('MTM reference read requires its STM/LTM owner')
        from MemberRead import read
        value = read(owner, address, concept)
        return value if live else self._value(value)

    def event_value(self, event, *, live=False):
        return self.read_member(event.occurrence, live=live)

    def member_references(self, reference, *, timeline=0):
        key = None if isinstance(reference, Token) else self.token_of(reference)
        if key is None and not isinstance(reference, Token):
            return ()
        entry = reference if isinstance(reference, Token) else self.entries[key]
        if not 0 <= timeline < len(entry.timelines):
            raise ValueError(f'identity {key!r} has no timeline {timeline}')
        concepts = entry.refinement.get('member_concepts', {})
        members = list(entry.refinement.get('members', ()))
        covered = {address for address, concept in members}
        members.extend((address, concepts.get(address, self.reading_of(address)))
                       for address in entry.occurrences if address not in covered)
        members.extend((event.occurrence, None) for event in entry.timelines[timeline].events
                       if event.role == 0 and event.before is not None)
        actual = {event.occurrence for event in entry.events}
        alternative = set(entry.refinement.get('alternative_mentions', ()))
        alternative.update(event.occurrence for branch in entry.timelines[1:]
                           for event in branch.events if event.occurrence not in actual)
        if timeline == 0:
            members = [(address, concept) for address, concept in members if address not in alternative]
        members.extend((('sym', cid), cid) for cid in dict.fromkeys(
            cid for cid in (entry.native, entry.symbol) if cid is not None))
        return tuple(dict.fromkeys(members))

    def value_of(self, reference, *, timeline=0, live_candidate=False, references=None):
        """Compute the collection from its member references on every read."""
        token = None if isinstance(reference, Token) else self.token_of(reference)
        if token is None and not isinstance(reference, Token):
            return None
        entry = reference if isinstance(reference, Token) else self.entries[token]
        if entry.order is not None:
            owner = self._owner()
            from FamiliarTier import centroid, support_order
            value = centroid(
                owner, entry.support,
                order=support_order(owner, entry.support, entry.order),
            )
            return value if live_candidate else self._value(value)
        members = self.member_references(entry if token is None else token, timeline=timeline)
        events = [event for event in entry.timelines[timeline].events
                  if event.role == 0 and event.before is not None]
        if events:
            latest = events[-1]
            clock = entry.refinement.get('event_links', {}).get(latest.occurrence)
            eligible = {address for address, concept in members}
            later = () if clock is None or timeline != 0 else tuple(
                (address, self.reading_of(address))
                for address in entry.occurrences if address in eligible
                if entry.refinement.get('mentions', {}).get(address, (None, -1))[1] > clock[1]
            )
            members = ((latest.occurrence, None), *later)
        if references is not None and not events:
            members = tuple(dict.fromkeys((*references, *members)))
        if not members:
            alternative = set(entry.refinement.get('alternative_mentions', ()))
            alternative.update(event.occurrence for branch in entry.timelines[1:]
                               for event in branch.events)
            if timeline == 0 and entry.occurrences and all(
                    address in alternative for address in entry.occurrences):
                return torch.zeros_like(self.read_member(entry.occurrences[0], live=live_candidate))
            raise ValueError(f'identity {token!r} has no member references')
        values, percepts = [], {}
        for address, concept in members:
            ref = address if concept is None else concept
            if isinstance(ref, tuple) and ref[:1] == ('bp',):
                if ref not in percepts:
                    percepts[ref] = self.read_member(address, concept, live=live_candidate)
                values.append(percepts[ref])
            else:
                values.append(self.read_member(address, concept, live=live_candidate))
        if any(value.shape != values[0].shape for value in values):
            raise ValueError(f'identity {token!r} references have different widths')
        return torch.stack(values).amax(0)

    def record_link(self, reference, occurrence, stream, *, kind=None, order=None):
        """The member's path count is the count of kept closes, not world time."""
        key = self.token_of(reference)
        if key is None:
            raise ValueError('link count requires a retained collection')
        entry = self.entries[key]
        refinement = dict(entry.refinement)
        mentions = dict(refinement.get('mentions', {}))
        mentions[occurrence] = (stream, self.closes.get(stream, 0) + 1)
        refinement['mentions'] = mentions
        if kind is not None:
            if refinement.get('member_kind', kind) != kind:
                raise ValueError('a collection cannot mix member kinds')
            refinement.setdefault('member_kind', kind)
        if order is not None:
            if refinement.get('member_order', order) != order:
                raise ValueError('a collection cannot mix member orders')
            refinement.setdefault('member_order', order)
        self.entries[key] = replace(entry, refinement=refinement)
        self.keep_access(key, stream)
        return key

    def alternative_mention(self, occurrence):
        """Retain an alias on an alternative without adding it to actuality."""
        key = self.token_of(occurrence)
        if key is None:
            raise ValueError('an alternative mention requires its retained identity')
        entry = self.entries[key]
        refinement = dict(entry.refinement)
        refinement['alternative_mentions'] = tuple(dict.fromkeys(
            (*refinement.get('alternative_mentions', ()), occurrence)))
        self.entries[key] = replace(entry, refinement=refinement)

    def in_window(self, reference, stream):
        key = self.token_of(reference)
        if key is None:
            return False
        mentions = self.entries[key].refinement.get('mentions', {})
        latest = max((count for member_stream, count in mentions.values()
                      if member_stream == stream), default=None)
        return latest is not None and self.closes.get(stream, 0) + 1 - latest <= self.horizon

    def open(self, occurrence, *, kind, when, value, reading=None, native=None, pending=None, where=None,
             transient=None, retain=()):
        value = self._value(value)
        previous = self.reading_of(occurrence)
        if previous is not None:
            reading = previous
        pending = kind is None if pending is None else pending
        if type(pending) is not bool or (pending and kind not in (None, NULL_CONCEPT)):
            raise ValueError('a pending identity has no resolved kind other than the null concept')
        if self.token_of(occurrence) != occurrence:
            self._detach(occurrence)
        if occurrence in self.entries:
            entry = self.entries[occurrence]
            self.entries[occurrence] = entry.with_actual(
                count=entry.count + 1,
                when=when,
                pending=entry.pending and pending,
                where=self._where(where, entry.where),
            )
            self.names[occurrence] = Name(occurrence, reading)
            return occurrence
        self._room(retain)
        identity = self._allocate_id(transient)
        self.entries[occurrence] = Token(
            (occurrence,), kind, 1, when, (Timeline(()),),
            native=native, pending=pending, transient=identity, where=self._where(where),
        )
        self.names[occurrence] = Name(occurrence, reading)
        return occurrence

    def append_path(self, key, occurrence, *, kind, when, where, stream, order, concept=None):
        """Collections may share a member; a name still has one referent."""
        if key is None:
            key = ('collection', kind, occurrence, concept)
            if key not in self.entries:
                self._room()
                self.entries[key] = Token(
                    (), None, 0, when, (Timeline(()),),
                    transient=self._allocate_id(), where=self._where(where),
                )
        entry = self.entries[key]
        members = entry.occurrences if occurrence in entry.occurrences else (*entry.occurrences, occurrence)
        self.entries[key] = replace(
            entry, occurrences=members, count=entry.count + 1,
            when=when, where=self._where(where, entry.where),
        )
        return self.record_link(key, occurrence, stream, kind=kind, order=order)

    def bind(self, antecedent, occurrence, *, kind, when, value=None, reading=None, where=None):
        token = self.token_of(antecedent)
        if token is None:
            return self.open(occurrence, kind=kind, when=when, value=value, reading=reading, where=where)
        previous = self.reading_of(occurrence)
        if previous is not None:
            reading = previous
        if self.token_of(occurrence) != token:
            self._detach(occurrence)
        entry = self.entries[token]
        uses = entry.occurrences
        if occurrence not in uses:
            uses += (occurrence,)
        if value is not None:
            self._value(value)
        self.entries[token] = entry.with_actual(
            occurrences=uses,
            kind=kind if entry.kind is None else entry.kind,
            pending=entry.pending and kind in (None, NULL_CONCEPT),
            count=entry.count + 1, when=when, where=self._where(where, entry.where),
        )
        self.names[occurrence] = Name(token, reading)
        return token

    def alternative(self, token, *, when, before=None):
        """Continue a reference path from the actual prefix, without a value copy."""
        key = self.token_of(token)
        if key is None:
            raise ValueError('an alternative requires a retained identity')
        entry = self.entries[key]
        if len(entry.timelines) == 1:
            self.entries[key] = replace(
                entry, when=when,
                timelines=(*entry.timelines, Timeline(entry.events)),
            )
        return len(self.entries[key].timelines) - 1

    def event(self, token, occurrence, *, verb, role, when, before=None, basis=None,
              modifiers=(), timeline=0, case_value=None, verb_meaning=None):
        key = self.token_of(token)
        if key is None or role not in (0, 2) or type(verb) is not int or verb <= 0:
            raise ValueError('an event requires a retained identity, verb and participant role')
        entry = self.entries[key]
        if type(timeline) is not int or not 0 <= timeline < len(entry.timelines):
            raise ValueError('an event requires a retained timeline')
        old = entry.timelines[timeline]
        if case_value is not None and (self._value(case_value).shape != self.value_of(key).shape or
                                     bool(((case_value < 0) | (case_value > 1)).any())):
            raise ValueError('an event case test requires its native content shape and chart')
        event = Event(
            occurrence, verb, role, when,
            None if before is None else self._value(before),
            self._value(basis) if torch.is_tensor(basis) else basis,
            modifiers=tuple(self._value(value) for value in modifiers),
            case_value=None if case_value is None else self._value(case_value),
            verb_meaning=None if verb_meaning is None else self._value(verb_meaning),
        )
        previous = next((item for item in old.events
                         if (item.occurrence, item.role) == (occurrence, role)), None)
        if previous is not None:
            event = replace(event, taught=previous.taught, modal_taught=previous.modal_taught)
            events = tuple(event if item is previous else item for item in old.events)
        else:
            events = (*old.events, event)
        refinement = dict(entry.refinement)
        stream = next(reversed(self.accesses.get(key, {})), None)
        links = dict(refinement.get('event_links', {}))
        links[occurrence] = (stream, self.closes.get(stream, 0) + 1)
        refinement['event_links'] = links
        self.entries[key] = replace(entry, when=when, refinement=refinement, timelines=tuple(
            Timeline(events if index == timeline else item.events)
            for index, item in enumerate(entry.timelines)))

    def _detach(self, occurrence):
        """Detach a mention; an event with this address has its own owner."""
        if occurrence in self.entries and (self.entries[occurrence].order is not None or occurrence[:1] == ('collection',)):
            self._release_id(self.entries.pop(occurrence))
            self.accesses.pop(occurrence, None)
            return
        name = self.names.pop(occurrence, None)
        if name is not None:
            token, entry = name.token, self.entries[name.token]
            if token == occurrence:
                self._release_id(entry)
                del self.entries[token]
                self.accesses.pop(token, None)
                self.names = {address: n for address, n in self.names.items() if n.token != token}
            else:
                refinement = dict(entry.refinement)
                if 'alternative_mentions' in refinement:
                    refinement['alternative_mentions'] = tuple(
                        member for member in refinement['alternative_mentions'] if member != occurrence
                    )
                self.entries[token] = replace(
                    entry,
                    occurrences=tuple(address for address in entry.occurrences if address != occurrence),
                    refinement=refinement,
                )

    def forget(self, occurrence):
        self._detach(occurrence)
        for token, entry in tuple(self.entries.items()):
            uses = tuple(member for member in entry.occurrences if member != occurrence)
            if token[:1] == ('collection',) and not uses:
                self._release_id(entry)
                self.entries.pop(token)
                self.accesses.pop(token, None)
                continue
            refinement = dict(entry.refinement)
            refinement['members'] = tuple(member for member in refinement.get('members', ()) if member[0] != occurrence)
            if 'alternative_mentions' in refinement:
                refinement['alternative_mentions'] = tuple(
                    member for member in refinement['alternative_mentions'] if member != occurrence
                )
            for name in ('mentions', 'event_links', 'member_concepts'):
                if name in refinement:
                    refinement[name] = {key: value for key, value in refinement[name].items() if key != occurrence}
            self.entries[token] = replace(
                entry, occurrences=uses, refinement=refinement,
                timelines=tuple(
                    Timeline(tuple(event for event in timeline.events if event.occurrence != occurrence))
                    for timeline in entry.timelines
                ),
            )

    def merge(self, token, into, *, when):
        """Join a pending object without moving the antecedent's existing uses."""
        source, target = self.token_of(token), self.token_of(into)
        if source is None or target is None:
            raise ValueError('MTM merge requires two retained tokens')
        if source == target:
            return target
        previous, antecedent = self.entries[source], self.entries[target]
        for field_name in ('member_kind', 'member_order'):
            left, right = previous.refinement.get(field_name), antecedent.refinement.get(field_name)
            if left is not None and right is not None and left != right:
                raise ValueError(f'a merge cannot mix collection kinds or orders: {field_name} {left!r} != {right!r}')
        if previous.refinement.get('member_kind') in ('state', 'event', 'percept'):
            from ConceptualMatch import match
            left, right = self.value_of(source), self.value_of(target)
            covered, covers = match(left, right)
            if not bool((covered == 1) | (covers == 1)):
                raise ValueError('a merge requires containment between its collections')
        mentions = {**previous.refinement.get('mentions', {}), **antecedent.refinement.get('mentions', {})}
        members = tuple(dict.fromkeys((*antecedent.occurrences, *previous.occurrences)))
        members = tuple(sorted(members, key=lambda member: mentions.get(member, (None, -1))[1]))
        self.entries[target] = antecedent.with_actual(
            occurrences=members,
            count=antecedent.count + previous.count, when=when,
            kind=previous.kind if antecedent.kind is None else antecedent.kind,
            pending=antecedent.pending and previous.pending,
            events=antecedent.events + tuple(
                event for event in previous.events
                if not any((other.occurrence, other.role) == (event.occurrence, event.role)
                           for other in antecedent.events)
            ),
        )
        self.entries[target] = replace(
            self.entries[target],
            timelines=(*self.entries[target].timelines, *previous.timelines[1:]),
        )
        for occurrence, name in tuple(self.names.items()):
            if name.token == source:
                self.names[occurrence] = replace(name, token=target)
        refinement = dict(self.entries[target].refinement)
        refinement['mentions'] = {
            **previous.refinement.get('mentions', {}),
            **refinement.get('mentions', {}),
        }
        refinement['members'] = tuple(dict.fromkeys(
            (*previous.refinement.get('members', ()), *refinement.get('members', ()))
        ))
        if 'alternative_mentions' in previous.refinement or 'alternative_mentions' in refinement:
            refinement['alternative_mentions'] = tuple(dict.fromkeys((
                *previous.refinement.get('alternative_mentions', ()),
                *refinement.get('alternative_mentions', ()),
            )))
        for field_name in ('member_concepts', 'event_links'):
            refinement[field_name] = {**previous.refinement.get(field_name, {}), **refinement.get(field_name, {})}
        self.entries[target] = replace(self.entries[target], refinement=refinement)
        for stream, count in self.accesses.pop(source, {}).items():
            retained = self.accesses.setdefault(target, {})
            retained[stream] = max(count, retained.get(stream, 0))
        self._release_id(previous)
        del self.entries[source]
        return target

    def retained_references(self, namespace):
        """Live indices for Sleep, including events on alternative timelines."""
        held = set(self.pending)
        for key, entry in self.entries.items():
            held.add(key)
            held.update(entry.occurrences)
            held.update(address for address, _ in entry.refinement.get('members', ()))
            held.update(event.occurrence for branch in entry.timelines for event in branch.events)
        return {ref for ref in held if isinstance(ref, tuple)
                and (ref[:2] == ('ltm', namespace) or ref[:1] == ('sym',))}

    def close(self, store, *, stream=None, references=()):
        """Advance once after a kept sentence; staging and reads never call this."""
        self.pending_step += 1
        self.pending = {
            key: value for key, value in self.pending.items()
            if self.pending_step - value[0] <= self.horizon
        }
        count = self.closes.get(stream, 0) + 1
        self.closes[stream] = count
        for key, entry in self.entries.items():
            if entry.order is None:
                self.accesses.setdefault(key, {stream: count})
        for reference in references:
            key = self.token_of(reference)
            if key is not None:
                self.accesses.setdefault(key, {})[stream] = count
                entry = self.entries[key]
                if entry.order is None and reference in self.names:
                    refinement = dict(entry.refinement)
                    mentions = {
                        address: seen for address, seen in refinement.get('mentions', {}).items()
                        if self.closes.get(seen[0], 0) - seen[1] <= self.horizon
                    }
                    mentions.setdefault(reference, (stream, count))
                    refinement['mentions'] = mentions
                    self.entries[key] = replace(entry, refinement=refinement)
        for key, accesses in tuple(self.accesses.items()):
            if stream in accesses and count - accesses[stream] > self.horizon:
                del accesses[stream]
                if not accesses:
                    self._detach(key)
        for key, entry in tuple(self.entries.items()):
            readings = tuple(
                item for item in entry.readings
                if self.closes.get(item[0], 0) - item[1] <= self.horizon
            )
            if readings != entry.readings:
                self.entries[key] = replace(
                    entry, readings=readings,
                    count=len(readings) if entry.order is not None else entry.count,
                )

    def state(self):
        """Checkpoint only committed values; export owns every tensor copy."""
        def snapshot(value):
            return _snapshot_tensor(value, cpu=True) if torch.is_tensor(value) else value

        def event_state(event):
            return (
                event.occurrence, event.verb, event.role, event.when,
                snapshot(event.before), snapshot(event.basis), event.taught,
                tuple(map(snapshot, event.modifiers)), event.modal_taught,
                snapshot(event.case_value), snapshot(event.verb_meaning),
            )

        return dict(
            version=13, pending=copy.deepcopy(self.pending), pending_step=self.pending_step,
            candidate_counter=self.candidate_counter, field_width=self.field_width,
            transient_ids=snapshot(self.transient_ids), transient_used=snapshot(self.transient_used),
            closes=tuple(self.closes.items()),
            accesses=tuple((key, tuple(value.items())) for key, value in self.accesses.items()),
            entries=tuple(
                dict(
                    key=key, occurrences=entry.occurrences,
                    kind=entry.kind, count=entry.count, when=entry.when,
                    native=entry.native, pending=entry.pending, symbol=entry.symbol,
                    transient=entry.transient, where=snapshot(entry.where),
                    order=entry.order, support=dict(entry.support), mass=entry.mass,
                    readings=entry.readings, refinement=copy.deepcopy(entry.refinement),
                    timelines=tuple(tuple(map(event_state, timeline.events)) for timeline in entry.timelines),
                )
                for key, entry in self.entries.items()
            ),
            names=tuple((mention, name.token, name.reading) for mention, name in self.names.items()),
        )

    def restore(self, state, *, device=None):
        """Validate a complete pool before replacing its current context."""
        if state is None:
            self.entries, self.names, self.pending = {}, {}, {}
            self.pending_step = 0
            self.closes, self.accesses = {}, {}
            self.transient_used.zero_()
            self.candidate_counter = 0
            return
        if not isinstance(state, dict) or state.get('version') not in (8, 9, 10, 11, 12, 13, 14):
            raise ValueError('unsupported MTM transient pool version')
        counter = state.get('candidate_counter', 0)
        if type(counter) is not int or counter < 0 or state.get('field_width', self.field_width) != self.field_width:
            raise ValueError('candidate checkpoint disagrees with construction')
        ids, used = state.get('transient_ids'), state.get('transient_used')
        if (not torch.is_tensor(ids) or ids.dtype != torch.long or not torch.equal(ids.cpu(), self.transient_ids.cpu())
                or not torch.is_tensor(used) or used.dtype != torch.bool or used.shape != self.transient_used.shape):
            raise ValueError('identity transient pool disagrees with construction')
        if state['version'] >= 6 and 'documents' in state:
            raise ValueError('identity checkpoint contains retired document provenance')

        def address(value):
            return (isinstance(value, tuple) and len(value) == 3 and value[0] == 'ltm'
                    and isinstance(value[1], str) and type(value[2]) is int)

        def percept(value):
            return (state['version'] >= 13 and isinstance(value, tuple) and len(value) == 2
                    and value[0] == 'bp' and type(value[1]) is int and value[1] >= 0)

        def occurrence(value):
            return address(value) or percept(value)

        def symbol(value):
            return value is None or type(value) is int and value > 0

        def sentence(value):
            return address(value) or (isinstance(value, tuple) and len(value) == 2
                and value[0] == 'sym' and type(value[1]) is int and value[1] > 0)

        if not all(isinstance(state.get(f_name), (tuple, list)) for f_name in ('entries', 'names')):
            raise ValueError('identity checkpoint requires entries and names')
        entries, names = {}, {}
        for record in state['entries']:
            required = ('timelines',) if state['version'] >= 5 else ('value', 'events')
            if not isinstance(record, dict) or not set(('key', 'occurrences', 'kind', 'count',
                    'when', 'native', *required)) <= record.keys():
                raise ValueError('incomplete identity checkpoint entry')
            key, uses = record['key'], tuple(record['occurrences'])
            collection = (isinstance(key, tuple) and len(key) in (3, 4) and key[0] == 'collection'
                          and (sentence(key[2]) or percept(key[2])))
            candidate = (isinstance(key, tuple) and len(key) == 2 and key[0] == 'candidate'
                         and type(key[1]) is int and 0 <= key[1] < counter)
            if (key in entries or (candidate and uses) or (not candidate and
                    (not (occurrence(key) or collection)
                     or not all((sentence(use) or percept(use)) if collection else occurrence(use) for use in uses)
                     or (not collection and key not in uses)
                     or len(set(uses)) != len(uses)))):
                raise ValueError('invalid identity checkpoint membership')
            order, support = record.get('order'), self._support(record.get('support', {}))
            if (candidate and (type(order) is not int or order < 0 or not support)
                    or not candidate and (order is not None or support)
                    or len(support) != len(record.get('support', {}))):
                raise ValueError('invalid candidate checkpoint support')
            if (not symbol(record['kind']) or not symbol(record['native']) or
                    type(record['count']) is not int or record['count'] < len(uses) or
                    type(record['when']) is not int):
                raise ValueError('invalid identity checkpoint metadata')
            pending = record['kind'] is None if state['version'] == 1 else record.get('pending')
            if type(pending) is not bool or (pending and record['kind'] not in (None, NULL_CONCEPT)):
                raise ValueError('invalid identity checkpoint pending state')
            saved = record['timelines'] if state['version'] >= 5 else ((record['events'], record['value']),)
            if not isinstance(saved, (tuple, list)) or not saved:
                raise ValueError('identity checkpoint requires an actual timeline')
            timelines = []
            for timeline in saved:
                if state['version'] < 12:
                    if not isinstance(timeline, (tuple, list)) or len(timeline) != 2:
                        raise ValueError('invalid identity checkpoint timeline')
                    history, _retired_value = timeline
                    history = tuple((*event[:7], *event[8:]) for event in history)
                else:
                    history = timeline
                if not isinstance(history, (tuple, list)) or any(
                        not isinstance(event, (tuple, list)) or len(event) not in (10, 11) for event in history):
                    raise ValueError('invalid identity checkpoint event')
                events = tuple(Event(*event) for event in history)
                for event in events:
                    if event.case_value is not None and bool(((event.case_value < 0) | (event.case_value > 1)).any()):
                        raise ValueError('invalid identity event case test')
                    if (type(event.taught) is not bool or type(event.modal_taught) is not bool
                            or not isinstance(event.modifiers, (tuple, list))
                            or (event.basis is not None and not torch.is_tensor(event.basis)
                                and (type(event.basis) is not int or event.basis < -1))):
                        raise ValueError('invalid identity event basis or teacher metadata')
                    snapshots = [value for value in (event.before, event.case_value, event.verb_meaning,
                                 *event.modifiers) if value is not None]
                    if snapshots and any(self._value(value).shape != snapshots[0].shape for value in snapshots):
                        raise ValueError('invalid identity event snapshot')

                def move(value):
                    value = self._value(value)
                    return value if device is None else value.to(device)

                events = tuple(
                    replace(
                        event,
                        before=None if event.before is None else move(event.before),
                        case_value=None if event.case_value is None else move(event.case_value),
                        verb_meaning=None if event.verb_meaning is None else move(event.verb_meaning),
                        modifiers=tuple(move(item) for item in event.modifiers),
                        basis=move(event.basis) if torch.is_tensor(event.basis) else event.basis,
                    )
                    for event in events
                )
                if (any(not sentence(event.occurrence) or event.role not in (0, 2) or
                        type(event.verb) is not int or event.verb <= 0 or type(event.when) is not int
                        for event in events) or len({(event.occurrence, event.role) for event in events}) != len(events)):
                    raise ValueError('invalid identity checkpoint event')
                timelines.append(Timeline(events))
            refinement = record.get('refinement', {})
            if not isinstance(refinement, dict):
                raise ValueError('invalid identity checkpoint refinement')
            if any(member not in uses for member in refinement.get('alternative_mentions', ())):
                raise ValueError('invalid identity checkpoint alternative mention')
            if percept(key) and (refinement.get('promoted_percept') != key[1]
                                or record.get('transient') is not None):
                raise ValueError('a retained basic percept requires its native reference, not a transient identity')
            for member in refinement.get('members', ()):
                if (not isinstance(member, (tuple, list)) or len(member) != 2 or member[0] not in uses
                        or not (symbol(member[1]) or isinstance(member[1], tuple) and len(member[1]) == 2
                            and member[1][0] == 'bp' and type(member[1][1]) is int and member[1][1] >= 0)):
                    raise ValueError('invalid identity checkpoint member reference')
            entries[key] = Token(
                uses, record['kind'], record['count'], record['when'],
                tuple(timelines), record['native'], pending, record.get('symbol'),
                record.get('transient'), self._where(record.get('where')),
                order, support, float(record.get('mass', 0.)),
                tuple(record.get('readings', ())), copy.deepcopy(record.get('refinement', {})),
            )
            if not symbol(record.get('symbol')):
                raise ValueError('invalid identity checkpoint promoted symbol')
        for mention, token, reading in state['names']:
            if (not occurrence(mention) or not occurrence(token)
                    or not symbol(reading) or mention in names or token not in entries
                    or mention not in entries[token].occurrences):
                raise ValueError('invalid identity checkpoint name')
            names[mention] = Name(token, reading)
        if (len(entries) > self.capacity or len(names) != sum(len(entry.occurrences)
                for key, entry in entries.items() if key[:1] != ('collection',))):
            raise ValueError('identity checkpoint exceeds capacity or omits a name')
        clocks, accesses = {}, {}
        if state['version'] >= 3:
            try:
                clocks = dict(state['closes'])
                accesses = {key: dict(value) for key, value in state['accesses']}
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError('invalid identity checkpoint expiry metadata') from error
            if (any((stream is not None and (type(stream) is not int or stream < 0)) or
                    type(clock) is not int or clock < 0 for stream, clock in clocks.items())
                    or any(key not in entries or not value or any(
                        (stream is not None and (type(stream) is not int or stream < 0)) or
                        type(clock) is not int or not 0 <= clock <= clocks.get(stream, 0) + 1
                        for stream, clock in value.items()) for key, value in accesses.items())):
                raise ValueError('invalid identity checkpoint expiry metadata')
        claimed = [entry.transient for entry in entries.values() if entry.symbol is None
                   and 'promoted_percept' not in entry.refinement]
        if (any(type(identity) is not int or identity not in range(self.transient_base, self.transient_base + self.capacity) for identity in claimed)
                or len(claimed) != len(set(claimed))
                or any(entry.transient is not None for entry in entries.values() if entry.symbol is not None)
                or not torch.equal(used.cpu(), torch.tensor([int(identity) in claimed for identity in ids.cpu().tolist()], device='cpu'))):
            raise ValueError('identity checkpoint transient assignments are inconsistent')
        self.transient_used.copy_(used.cpu())
        self.entries, self.names = entries, names
        self.pending = copy.deepcopy(state.get('pending', {}))
        self.pending_step = int(state.get('pending_step', 0))
        self.closes, self.accesses = clocks, accesses
        self.candidate_counter = counter
        self.migration_report = dict(
            source=state['version'], target=12,
            dropped_values=sum(len(record['timelines']) for record in state['entries']) if state['version'] < 12 else 0,
            dropped_event_after=sum(len(timeline[0]) for record in state['entries'] for timeline in record['timelines']) if state['version'] < 12 else 0,
        )

    @torch.no_grad()
    def pack_free_transient_ids(self, device=None):
        """Pack unused transient MTM identities to the front, padded with ``-1``."""
        avail = ~self.transient_used
        # A permutation, including the padding, so every scatter index is unique.
        rank = avail.long().cumsum(0)
        count = rank[-1]
        position = self.transient_ids - self.transient_base
        dest = torch.where(avail, rank - 1, count + position - rank)
        packed = torch.empty_like(position).scatter(0, dest, self.transient_ids.masked_fill(~avail, -1))
        if device is not None:
            return packed.to(device), count.to(device)
        return packed, count
