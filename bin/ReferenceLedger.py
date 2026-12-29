"""Device seat tables and the Python payload view for reference close.

The ledger owns the entry, name, pending, event and clock tensors. Legacy
readers still request Python keys and variable-length timelines. Runtime
bind, apply and dequeue use TemporaryPools.BindSymbolLinks directly.
"""

from __future__ import annotations

import collections
from bisect import bisect_left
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
# ``None`` in an int64 table column; no identity, kind, clock or reading uses it.
_NONE = torch.iinfo(torch.int64).min
_BIG = torch.iinfo(torch.int64).max

# Entry table columns (one int64 row per seat).
(E_KEY, E_TRANSIENT, E_SYMBOL, E_NATIVE, E_KIND, E_ORDER, E_WHEN, E_COUNT,
 E_PENDING, E_CANDIDATE, E_COLLECTION, E_REFERENCE, E_PROMOTED, E_ADDRESS,
 E_TIMELINES, E_CHUNK, E_BIRTH) = range(17)
ENTRY_FIELDS = 17
# Timeline (event) table columns.
V_SEAT, V_TIMELINE, V_CODE, V_ROLE, V_VERB, V_WHEN = range(6)
EVENT_FIELDS = 6
# Name table columns.
N_MENTION, N_TOKEN, N_READING, N_BIRTH = range(4)
NAME_FIELDS = 4
# Pending table columns.
P_KEY, P_STEP, P_BIRTH = range(3)
PENDING_FIELDS = 3


class _KeyCodes:
    """Injective int64 codes for MTM keys, so device tables can match them.

    Addresses (``('ltm', ns, i)``, ``('bp', i)``, ``('sym', i)``,
    ``('candidate', n)``) encode structurally; any other hashable key (e.g. a
    collection key) is interned with a reference count and its code recycled
    once no table row holds it. Equal keys (dict equality) get equal codes.
    """

    _TAGS = {'ltm': 1, 'bp': 2, 'sym': 3, 'candidate': 4}
    _GENERIC = 8
    _SHIFT = 59
    _LOW = 1 << 40

    def __init__(self):
        self._spaces = {}
        self._generic = {}
        self._free = []
        self._next = 0

    def _structural(self, key, *, create=False):
        if type(key) is not tuple or not key or not isinstance(key[0], str):
            return None
        tag = self._TAGS.get(key[0])
        if tag == 1:
            if (len(key) == 3 and isinstance(key[1], str) and isinstance(key[2], int)
                    and 0 <= key[2] < self._LOW):
                space = self._spaces.get(key[1])
                if space is None:
                    if not create or len(self._spaces) >= 1 << 18:
                        return None
                    space = self._spaces[key[1]] = len(self._spaces)
                return (tag << self._SHIFT) | (space << 40) | int(key[2])
        elif tag is not None:
            if len(key) == 2 and isinstance(key[1], int) and 0 <= key[1] < self._LOW:
                return (tag << self._SHIFT) | int(key[1])
        return None

    def lookup(self, key):
        """The key's code, or ``None`` when no table row can hold it."""
        code = self._structural(key)
        if code is not None:
            return code
        try:
            record = self._generic.get(key)
        except TypeError:
            return None
        return None if record is None else record[0]

    def acquire(self, key):
        code = self._structural(key, create=True)
        if code is not None:
            return code
        record = self._generic.get(key)
        if record is None:
            low = self._free.pop() if self._free else self._next
            if low == self._next:
                self._next += 1
            record = self._generic[key] = [(self._GENERIC << self._SHIFT) | low, 0]
        record[1] += 1
        return record[0]

    def release(self, key):
        if self._structural(key) is not None:
            return
        record = self._generic.get(key)
        if record is None:
            return
        record[1] -= 1
        if record[1] <= 0:
            del self._generic[key]
            self._free.append(record[0] & ((1 << self._SHIFT) - 1))


def _column(value):
    """One scalar Token field as an int64 table cell (``None`` -> ``_NONE``)."""
    if value is None:
        return _NONE
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return _NONE


class _LedgerTable(dict):
    """Cold ``dict`` adapter over one of the ledger's device tables.

    Every mutation writes the device table first (the authority for seat,
    liveness, identity, order and eviction) and then this payload view, which
    holds the variable-length Python objects (``Token`` / ``Name`` / pending
    meaning) for checkpoints, tests and reports. Hot-path decisions in
    :class:`ReferenceLedger` query the tensors, never this mapping.
    """

    def __init__(self, ledger, kind):
        super().__init__()
        self.__dict__['_ledger'] = ledger
        self.__dict__['_kind'] = kind

    def restore_payload(self, saved):
        """Assessment restores the tensor seats separately in the same snapshot."""
        dict.clear(self)
        dict.update(self, saved)

    def _hooks(self):
        return self.__dict__.get('_ledger'), self.__dict__.get('_kind')

    def __setitem__(self, key, value):
        ledger, kind = self._hooks()
        if ledger is not None:
            getattr(ledger, f'_write_{kind}')(key, dict.get(self, key, _MISSING), value)
        dict.__setitem__(self, key, value)

    def __delitem__(self, key):
        old = dict.__getitem__(self, key)
        ledger, kind = self._hooks()
        if ledger is not None:
            getattr(ledger, f'_erase_{kind}')(key, old)
        dict.__delitem__(self, key)

    def pop(self, key, default=_MISSING):
        if key in self:
            value = dict.__getitem__(self, key)
            del self[key]
            return value
        if default is _MISSING:
            raise KeyError(key)
        return default

    def popitem(self):
        if not self:
            raise KeyError('popitem(): dictionary is empty')
        key = next(reversed(self))
        return key, self.pop(key)

    def setdefault(self, key, default=None):
        if key in self:
            return dict.__getitem__(self, key)
        self[key] = default
        return default

    def update(self, *args, **kwargs):
        for key, value in dict(*args, **kwargs).items():
            self[key] = value

    def __ior__(self, other):
        self.update(other)
        return self

    def clear(self):
        for key in list(self):
            del self[key]

    def replace(self, mapping):
        items = list(mapping.items()) if mapping else []
        self.clear()
        for key, value in items:
            self[key] = value

    def copy(self):
        return dict(self)

    __copy__ = copy

    def __deepcopy__(self, memo):
        ledger, kind = self._hooks()
        if ledger is not None and id(ledger) in memo:
            # Copied with its ledger: the ledger's buffers are copied too.
            new = type(self).__new__(type(self))
            memo[id(self)] = new
            new.__dict__['_ledger'] = memo[id(ledger)]
            new.__dict__['_kind'] = kind
            for key, value in dict.items(self):
                dict.__setitem__(new, copy.deepcopy(key, memo), copy.deepcopy(value, memo))
            return new
        # A standalone copy is a cold report: a plain dict.
        out = {}
        memo[id(self)] = out
        for key, value in dict.items(self):
            out[copy.deepcopy(key, memo)] = copy.deepcopy(value, memo)
        return out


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


def typed_transients(entries):
    """Snapshot scalar grants once for typed parse inspection.

    A training transaction can also serve an interactive or supervised
    reader. Leave its resident grants untouched until packet publication.
    """
    pending = [(key, token.transient) for key, token in entries.items()
               if torch.is_tensor(token.transient)]
    if not pending:
        return entries.items()
    keys, grants = zip(*pending)
    values = torch.stack(grants).tolist()
    ids = dict(zip(keys, values, strict=True))
    return ((key, replace(token, transient=ids[key]) if key in ids else token)
            for key, token in entries.items())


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
    transient: int | torch.Tensor | None = None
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


def _require_cold_resize():
    from BreakPacket import current
    if current() is not None:
        raise RuntimeError('reserve MTM tables before the brick')


class _StreamClockTensorMap(collections.abc.MutableMapping):
    """Preallocated tensor-backed map from stream key (None or non-neg int) to close tick."""

    def __init__(self, max_streams=64):
        size = int(max_streams) + 1
        self.storage = nn.Module()
        self.storage.register_buffer('_values', torch.zeros(size, dtype=torch.long), persistent=False)
        self.storage.register_buffer('_present', torch.zeros(size, dtype=torch.bool), persistent=False)
        self._py_values = [0] * size
        self._py_present = [False] * size
        self._count = 0

    @property
    def _values(self):
        return self.storage._values

    @_values.setter
    def _values(self, value):
        self.storage._values = value

    @property
    def _present(self):
        return self.storage._present

    @_present.setter
    def _present(self, value):
        self.storage._present = value

    def _slot(self, key, *, grow=False):
        if key is None:
            return 0
        if isinstance(key, bool) or not isinstance(key, int) or key < 0:
            raise KeyError(key)
        idx = int(key) + 1
        if idx >= self._values.shape[0]:
            if not grow:
                return None
            _require_cold_resize()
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
        self.storage = nn.Module()
        self.storage.register_buffer('_ticks', torch.zeros((cap, width), dtype=torch.long), persistent=False)
        self.storage.register_buffer('_present', torch.zeros((cap, width), dtype=torch.bool), persistent=False)
        # Each row's key code, so the ledger joins clocks to seats on device.
        self.storage.register_buffer('_row_codes', torch.full((cap,), _NONE, dtype=torch.long), persistent=False)
        self._codes = None
        self._key_to_row = {}
        self._rows = {}
        self._free_rows = list(range(cap - 1, -1, -1))

    @property
    def _ticks(self):
        return self.storage._ticks

    @_ticks.setter
    def _ticks(self, value):
        self.storage._ticks = value

    @property
    def _present(self):
        return self.storage._present

    @_present.setter
    def _present(self, value):
        self.storage._present = value

    @property
    def _row_codes(self):
        return self.storage._row_codes

    @_row_codes.setter
    def _row_codes(self, value):
        self.storage._row_codes = value

    def _claim(self, key, row):
        if self._codes is not None:
            self._row_codes[row] = self._codes.acquire(key)

    def _unclaim(self, key, row):
        if self._codes is not None:
            self._codes.release(key)
        self._row_codes[row] = _NONE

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
            _require_cold_resize()
            new_w = max(idx + 1, old_w * 2)
            rows = self._ticks.shape[0]
            nt = torch.zeros((rows, new_w), dtype=torch.long, device=self._ticks.device)
            np_ = torch.zeros((rows, new_w), dtype=torch.bool, device=self._present.device)
            nt[:, :old_w].copy_(self._ticks)
            np_[:, :old_w].copy_(self._present)
            self._ticks, self._present = nt, np_
        return idx

    def reserve_rows(self, additional):
        if len(self._free_rows) >= additional:
            return
        _require_cold_resize()
        old_cap, width = self._ticks.shape
        new_cap = max(old_cap * 2, len(self._rows) + additional)
        nt = torch.zeros((new_cap, width), dtype=torch.long, device=self._ticks.device)
        np_ = torch.zeros((new_cap, width), dtype=torch.bool, device=self._present.device)
        nt[:old_cap].copy_(self._ticks)
        np_[:old_cap].copy_(self._present)
        nc = torch.full((new_cap,), _NONE, dtype=torch.long, device=self._row_codes.device)
        nc[:old_cap].copy_(self._row_codes)
        self._ticks, self._present, self._row_codes = nt, np_, nc
        self._free_rows.extend(range(new_cap - 1, old_cap - 1, -1))

    def _alloc_row(self):
        self.reserve_rows(1)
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
            self._claim(key, row)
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
        self._claim(key, row)
        view = _AccessRowView(self, row)
        self._rows[key] = view
        if default:
            for stream, tick in default.items():
                view[stream] = tick
        return view

    def __delitem__(self, key):
        row = self._key_to_row.pop(key)
        del self._rows[key]
        self._unclaim(key, row)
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
        mapping = {k: dict(v) for k, v in dict(mapping).items()} if mapping else {}
        for key, row in self._key_to_row.items():
            self._unclaim(key, row)
        self._key_to_row.clear()
        self._rows.clear()
        cap = self._ticks.shape[0]
        self._free_rows = list(range(cap - 1, -1, -1))
        self._present.zero_()
        self._ticks.zero_()
        for key, uses in mapping.items():
            self[key] = uses

    def __eq__(self, other):
        if not isinstance(other, collections.abc.Mapping):
            return NotImplemented
        return len(self) == len(other) and all(k in other and self[k] == other[k] for k in self)

    def copy(self):
        return {k: v.copy() for k, v in self._rows.items()}


class ReferenceLedger(nn.Module):
    """Reference/candidate/pending bookkeeping for ``MediumTermMemory``.

    Canonical state lives in fixed-capacity preallocated tensors on the
    module's device: the entry table (one row per seat: key code, transient,
    symbol, native, kind, order, when, count, flags, birth) with its live
    mask, the timeline table (one row per event), the name table and the
    pending table, each with a live mask. Seat lookup is a masked match,
    allocation takes the first free seat, and eviction is a masked argmin.
    ``entries`` / ``names`` / ``pending`` are cold :class:`_LedgerTable` dict
    adapters holding each seat's Python payload for checkpoints and reports.
    """

    def __init__(self, capacity=64, horizon=16, *, n_vectors=1,
                 field_width=None, match_part=None):
        if capacity < 1:
            raise ValueError('mtmCapacity must be positive')
        if type(horizon) is not int or horizon < 1:
            raise ValueError('mtmHorizon must be positive')
        super().__init__()
        self.capacity = int(capacity)
        self._first_transient = int(n_vectors)
        # Request metadata contains only addresses. Prefixes of completed
        # bricks survive for pending references and checkpoint consumers.
        self._request_capacity = max(128, 4 * self.capacity)
        self._request_shapes = []
        self._trial_requests = []
        self._request_start = 0
        self._saved_slots = []
        for key in self._request_fields:
            self.register_buffer('request_' + key, torch.empty(0, 0), persistent=False)
            self.register_buffer('_saved_' + key, torch.empty(0, 0), persistent=False)
        self.horizon = horizon
        self._close_ticks = _StreamClockTensorMap()
        self._access_clocks = _AccessClockTensorMap(capacity=self.capacity)
        self.close_storage = self._close_ticks.storage
        self.access_storage = self._access_clocks.storage
        self.pending_step = 0
        self.field_width = min(256, int(n_vectors)) if field_width is None else int(field_width)
        self.match_part = None if match_part is None else float(match_part)
        if (self.field_width < 1
                or (self.match_part is not None and not 0 < self.match_part <= 1)):
            raise ValueError('invalid familiar-tier construction bounds')
        self.candidate_counter = 0
        self.register_buffer(
            'transient_ids',
            torch.arange(int(n_vectors), int(n_vectors) + self.capacity, dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            'transient_used',
            torch.zeros(self.capacity, dtype=torch.bool),
            persistent=False,
        )
        cap = self.capacity
        events = cap * max(4, int(horizon))
        names = cap * 4
        for name, shape, fill, dtype in (
                ('entry_rows', (cap, ENTRY_FIELDS), _NONE, torch.long),
                ('entry_live', (cap,), False, torch.bool),
                ('event_rows', (events, EVENT_FIELDS), _NONE, torch.long),
                ('event_live', (events,), False, torch.bool),
                ('name_rows', (names, NAME_FIELDS), _NONE, torch.long),
                ('name_live', (names,), False, torch.bool),
                ('pending_rows', (cap, PENDING_FIELDS), _NONE, torch.long),
                ('pending_live', (cap,), False, torch.bool)):
            self.register_buffer(name, torch.full(shape, fill, dtype=dtype), persistent=False)
        self._codes = _KeyCodes()
        self._access_clocks._codes = self._codes
        self._births = 0
        self._entry_table = _LedgerTable(self, 'entry')
        self._name_table = _LedgerTable(self, 'name')
        self._pending_table = _LedgerTable(self, 'pending')
        self._owner = None

    # ------------------------------------------------------------------
    # Device tables: the canonical MTM state.
    # ------------------------------------------------------------------
    _request_fields = ('cue', 'content', 'predicate')

    @torch.no_grad()
    def keep_request(self, request):
        """Own numerical evidence without making it part of semantic metadata."""
        from Meaning import require_sentence_tensor
        row = len(self._request_shapes) - len(self._saved_slots)
        slot = self._request_start + row
        if row == self._request_capacity:
            from BreakPacket import current
            packet = current()
            if packet is not None:
                require_sentence_tensor(torch.zeros((), dtype=torch.bool, device=packet.device),
                                        'reference request slab exhausted', OverflowError)
                return ('request_slot', -1)
            self.finish_requests()
            row = 0
        shapes = []
        for key in self._request_fields:
            value = request.get(key)
            shapes.append(None if value is None else tuple(value.shape))
            if value is None:
                continue
            require_sentence_tensor(torch.isfinite(value).all(), 'non-finite reference request')
            name = 'request_' + key
            slab = getattr(self, name)
            dtype = torch.promote_types(slab.dtype, value.dtype) if slab.numel() else value.dtype
            if not slab.numel() or slab.size(1) < value.numel() or slab.dtype != dtype:
                width = max(slab.size(1), value.numel(), 1)
                grown = value.new_zeros(self._request_capacity, width, dtype=dtype)
                if slab.numel():
                    grown[:, :slab.size(1)].copy_(slab)
                setattr(self, name, grown)
                slab = grown
            slab[row, :value.numel()].copy_(value.reshape(-1))
        self._request_shapes.append(tuple(shapes))
        return ('request_slot', slot)

    def trial_request(self, request):
        """The handle of a trial read's request, named below -1 and held only
        until the batch's break. The read is discarded, so it takes no row: a
        compiled break cannot recycle the slab, and one clause opens many menus."""
        slot = -2 - len(self._trial_requests)
        self._trial_requests.append({key: request.get(key) for key in self._request_fields})
        return ('request_slot', slot)

    def request_payload(self, slot):
        """Read one request on its owning device, including absent operands."""
        if type(slot) is not int:
            raise KeyError(slot)
        if slot == -1:
            from BreakPacket import current
            if current() is not None:
                return dict.fromkeys(self._request_fields)
        if slot < -1:
            if -2 - slot >= len(self._trial_requests):
                raise KeyError(slot)
            return {key: None if value is None else value.detach().clone()
                    for key, value in self._trial_requests[-2 - slot].items()}
        old = slot < self._request_start
        row = bisect_left(self._saved_slots, slot) if old else slot - self._request_start
        if old and (row == len(self._saved_slots) or self._saved_slots[row] != slot):
            raise KeyError(slot)
        index = row if old else len(self._saved_slots) + row
        if index >= len(self._request_shapes):
            raise KeyError(slot)
        prefix = '_saved_' if old else 'request_'
        return {key: None if shape is None else
                getattr(self, prefix + key)[row, :math.prod(shape)].reshape(shape).clone()
                for key, shape in zip(self._request_fields, self._request_shapes[index], strict=True)}

    def request_site(self, site, like):
        site = dict(site)
        handle = site.get('request')
        if handle is not None:
            tag, slot = handle
            if tag != 'request_slot':
                raise ValueError('unknown reference request')
            site.update(self.request_payload(slot))
        for key in self._request_fields:
            if site.get(key) is not None:
                site[key] = torch.as_tensor(site[key], device=like.device, dtype=like.dtype)
        return site

    def _reset_requests(self):
        self._request_shapes.clear()
        self._trial_requests.clear()
        self._request_start = 0
        self._saved_slots = []
        for key in self._request_fields:
            name = '_saved_' + key
            setattr(self, name, getattr(self, name).new_empty(0, 0))

    def _request_ids(self):
        count = len(self._request_shapes) - len(self._saved_slots)
        return [*self._saved_slots, *range(self._request_start, self._request_start + count)]

    def _pending_slots(self):
        """Walk only the bounded retained meanings at the brick break."""
        def visit(meaning):
            for _, site in dict(meaning.bindings).get('_reference_sites', ()):
                handle = dict(site).get('request')
                if handle and handle[0] == 'request_slot':
                    yield handle[1]
            for child in meaning.constituents:
                yield from visit(child)

        return {slot for _, meaning in self.pending.values() for slot in visit(meaning)}

    def finish_requests(self, *, prune=False):
        """Recycle the working page. At training breaks keep only pending sites.

        Direct inspection and migration can explicitly seal a page before
        publishing its owning meaning. Logical handles never name a reused row.
        """
        if prune:
            self._trial_requests.clear()
        ids = self._request_ids()
        old_count = len(self._saved_slots)
        count = len(ids) - old_count
        if not count and not (prune and old_count):
            return
        live = self._pending_slots() if prune else set(ids)
        keep = [i for i, slot in enumerate(ids) if slot in live]
        if not count and len(keep) == old_count:
            return
        for key in self._request_fields:
            name = '_saved_' + key
            slab = getattr(self, 'request_' + key)
            if not slab.numel():
                continue
            previous = getattr(self, name)
            if not keep:
                setattr(self, name, slab.new_empty(0, 0))
                continue
            # Archive just the selected rows. New or wider fields can
            # appear on a later page, so older rows may need zero padding.
            out = slab.new_zeros(len(keep), slab.shape[1])
            split = bisect_left(keep, old_count)
            if split and previous.numel():
                old = previous.index_select(0, previous.new_tensor(keep[:split], dtype=torch.long))
                out[:split, :old.size(1)].copy_(old)
            if split < len(keep):
                rows = slab.new_tensor(keep[split:], dtype=torch.long) - old_count
                out[split:].copy_(slab.index_select(0, rows))
            setattr(self, name, out)
        self._request_start += count
        self._saved_slots = [ids[i] for i in keep]
        self._request_shapes = [self._request_shapes[i] for i in keep]

    @property
    def entries(self):
        return self._entry_table

    @entries.setter
    def entries(self, value):
        self._entry_table.replace(value)

    @property
    def names(self):
        return self._name_table

    @names.setter
    def names(self, value):
        self._name_table.replace(value)

    @property
    def pending(self):
        return self._pending_table

    @pending.setter
    def pending(self, value):
        self._pending_table.replace(value)

    def _decode(self, kind, codes):
        """Only the variable-length Python payload view needs key objects."""
        table = getattr(self, '_' + kind + '_table')
        keys = {self._codes.lookup(key): key for key in table}
        return [keys.get(code) for code in codes]

    @property
    def _entry_keys(self):
        return self._decode('entry', self.entry_rows[:, E_KEY].tolist())

    def _birth(self):
        self._births += 1
        return self._births

    def reserve_admission(self, streams, depth):
        """Size typed record tables before acquiring a brick's tensor views."""
        additions = max(1, int(streams)) * max(1, int(depth))
        last = max(0, int(streams) - 1)
        self._close_ticks._slot(last, grow=True)
        self._access_clocks._col(last, grow=True)
        self._access_clocks.reserve_rows(additions)
        for kind in ('entry', 'name', 'pending'):
            required = len(getattr(self, '_' + kind + '_table')) + additions
            while len(getattr(self, kind + '_live')) < required:
                self._grow(kind)
        # Match construction's event room for every reserved entry, without
        # reading the device timeline occupancy to size an admission.
        while len(self.event_live) < len(self.entry_live) * max(4, int(self.horizon)):
            self._grow('event')

    def _grow(self, kind):
        """Cold import of a table larger than its initial capacity."""
        _require_cold_resize()
        rows = getattr(self, kind + '_rows')
        live = getattr(self, kind + '_live')
        setattr(self, kind + '_rows', torch.cat((rows, torch.full_like(rows, _NONE))))
        setattr(self, kind + '_live', torch.cat((live, torch.zeros_like(live))))

    def _write_slot(self, kind, key, old, columns):
        """Insert, replace or erase one record without reading a seat.

        All three layouts start with the key and end with insertion order.
        Keep the index one-dimensional even for a singleton to avoid the
        implicit scalar conversion of tensor[zero_dimensional_index].
        """
        from Meaning import require_sentence_tensor
        live = getattr(self, kind + '_live')
        inserting = old is _MISSING
        if inserting and len(getattr(self, '_' + kind + '_table')) >= len(live):
            self._grow(kind)
            live = getattr(self, kind + '_live')
        rows = getattr(self, kind + '_rows')
        code = self._codes.acquire(key) if inserting else self._codes.lookup(key)
        hit = live & (rows[:, 0] == code)
        mask = ~live if inserting else hit
        valid = mask.any() & (~hit.any() if inserting else True)
        require_sentence_tensor(valid, f'MTM {kind} table and payload disagree', RuntimeError)
        seat = mask.long().argmax().reshape(1)
        if columns is None:
            update = rows.new_full((1, rows.shape[1]), _NONE)
            self._codes.release(key)
        else:
            birth = rows.new_tensor([[self._birth()]]) if inserting else rows.index_select(0, seat)[:, -1:]
            if kind == 'entry' and torch.is_tensor(columns[0]):
                update = torch.cat((rows.new_tensor([[code]]), columns[0].reshape(1, 1),
                                    rows.new_tensor([columns[1:]]), birth), 1)
            else:
                update = torch.cat((rows.new_tensor([[code, *columns]]), birth), 1)
        rows.index_copy_(0, seat, torch.where(valid, update, rows.index_select(0, seat)))
        live.index_copy_(0, seat, torch.where(valid, columns is not None, live.index_select(0, seat)))
        return seat

    def ordered_codes(self, kind, mask):
        """Live addresses in insertion order with unused seats padded."""
        rows = getattr(self, kind + '_rows')
        order = torch.where(mask, rows[:, -1], _BIG).argsort()
        return torch.where(mask, rows[:, 0], _NONE)[order]

    def _ordered(self, kind, mask):
        """Decode a cold report in insertion order."""
        codes = self.ordered_codes(kind, mask).tolist()
        return self._decode(kind, (code for code in codes if code != _NONE))

    def _entry_row(self, key, token):
        refinement = getattr(token, 'refinement', None) or {}
        order = getattr(token, 'order', None)
        identity = getattr(token, 'transient', None)
        return [
            identity if torch.is_tensor(identity) else _column(identity), _column(getattr(token, 'symbol', None)),
            _column(getattr(token, 'native', None)), _column(getattr(token, 'kind', None)),
            _column(order), _column(getattr(token, 'when', None)), _column(getattr(token, 'count', None)),
            int(bool(getattr(token, 'pending', False))), int(order is not None),
            int(isinstance(key, tuple) and key[:1] == ('collection',)),
            int(refinement.get('member_kind', 'reference') == 'reference'),
            int('promoted_percept' in refinement),
            _column(key[-1] if isinstance(key, tuple) and key else None),
            len(getattr(token, 'timelines', ())),
            int(refinement.get('member_kind', 'reference') not in ('state', 'event', 'percept')),
        ]

    def _write_entry(self, key, old, token):
        seat = self._write_slot('entry', key, old, self._entry_row(key, token))
        identity = getattr(token, 'transient', None)
        if torch.is_tensor(identity) and identity is not getattr(old, 'transient', None):
            from BreakPacket import current
            packet = current()
            if packet is not None:
                def decode(value):
                    # Binding can replace a token, and eviction can reuse a
                    # seat. Only update the payload still owning this grant.
                    held = self.entries.get(key)
                    if held is not None and held.transient is identity:
                        dict.__setitem__(self.entries, key, replace(held, transient=value))
                packet.report_identity(identity, decode)
        old_timelines = None if old is _MISSING else getattr(old, 'timelines', None)
        timelines = getattr(token, 'timelines', None)
        if timelines is not old_timelines:
            self._write_events(seat, old_timelines, timelines)

    def _erase_entry(self, key, old):
        seat = self._write_slot('entry', key, old, None)
        self._write_events(seat, getattr(old, 'timelines', None), None)

    def _write_events(self, seat, old, new):
        """Replace one seat's rows of the timeline table."""
        for timeline in old or ():
            for event in timeline.events:
                self._codes.release(event.occurrence)
        self.event_live &= self.event_rows[:, V_SEAT] != seat
        rows = [
            [index, self._codes.acquire(event.occurrence), _column(event.role),
             _column(event.verb), _column(event.when)]
            for index, timeline in enumerate(new or ()) for event in timeline.events
        ]
        if not rows:
            return
        from BreakPacket import current
        from Meaning import require_sentence_tensor
        if current() is None:
            # Imports can outgrow the original timeline allocation.
            while int((~self.event_live).sum()) < len(rows):
                self._grow('event')
        room = (~self.event_live).sum() >= len(rows)
        require_sentence_tensor(room, 'MTM event capacity exhausted', OverflowError)
        if len(rows) > self.event_live.numel():
            return
        free = self.event_live.long().argsort(stable=True)[:len(rows)]
        events = torch.cat((seat.expand(len(rows), 1), self.event_rows.new_tensor(rows)), 1)
        self.event_rows[free] = torch.where(room, events, self.event_rows[free])
        self.event_live[free] = self.event_live[free] | room

    def _write_name(self, mention, old, name):
        token = self._codes.acquire(name.token)
        self._write_slot('name', mention, old, [token, _column(name.reading)])
        if old is not _MISSING:
            self._codes.release(old.token)

    def _erase_name(self, mention, old):
        self._write_slot('name', mention, old, None)
        self._codes.release(old.token)

    def _write_pending(self, key, old, value):
        self._write_slot('pending', key, old, [_column(value[0])])

    def _erase_pending(self, key, old):
        self._write_slot('pending', key, old, None)

    def live_keys(self, mask=None):
        """Retained keys (optionally where ``mask``), in insertion order."""
        live = self.entry_live if mask is None else self.entry_live & mask
        return self._ordered('entry', live)

    def _event_seats(self, code, role=0):
        """Seats holding an event at ``code`` in ``role``, as a mask (no read)."""
        rows = self.event_rows
        live = self.entry_live
        hit = self.event_live & (rows[:, V_CODE] == code) & (rows[:, V_ROLE] == role)
        seats = rows[:, V_SEAT].clamp(0, live.shape[0] - 1)
        return live & (rows.new_zeros(live.shape[0]).scatter_add_(0, seats, hit.long()) > 0)

    def tokens_at(self, occurrence):
        """Keys equal to ``occurrence`` or naming it as an actor event, in order."""
        code = self._codes.lookup(occurrence)
        if code is None:
            return []
        mask = (self.entry_live & (self.entry_rows[:, E_KEY] == code)) | self._event_seats(code)
        return self._ordered('entry', mask)

    def names_of(self, token):
        """The ``(mention, reading)`` names held for ``token``, in order."""
        code = self._codes.lookup(token)
        if code is None:
            return []
        mask = self.name_live & (self.name_rows[:, N_TOKEN] == code)
        names = dict.__getitem__
        return [(key, names(self._name_table, key).reading) for key in self._ordered('name', mask)]

    def table_report(self):
        """Cold consistency check between device tables and payload views."""
        live = self.live_keys()
        return dict(
            entries=len(live), names=int(self.name_live.sum()), pending=int(self.pending_live.sum()),
            events=int(self.event_live.sum()),
            consistent=(live == list(self._entry_table)
                        and int(self.name_live.sum()) == len(self._name_table)
                        and int(self.pending_live.sum()) == len(self._pending_table)
                        and int(self.event_live.sum()) == sum(
                            len(timeline.events) for entry in self._entry_table.values()
                            for timeline in entry.timelines)),
        )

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
        code = self._codes.lookup(reference)
        live = self.pending_live
        held = live & (self.pending_rows[:, P_KEY] == (_NONE if code is None else code))
        # Masked argmin eviction of the oldest held step (ties: first held).
        steps = torch.where(live, self.pending_rows[:, P_STEP], _BIG)
        oldest = torch.where(live & (steps == steps.amin()), self.pending_rows[:, P_BIRTH], _BIG).argmin()
        key_code = self.pending_rows[:, P_KEY].gather(0, oldest.reshape(1))[0]
        known, count, oldest = torch.stack((held.any().long(), live.sum(), key_code)).tolist()
        if not known and count >= self.capacity:
            del self.pending[self._decode('pending', [oldest])[0]]
        from Meaning import ConceptualMeaning

        def owned(value):
            return ConceptualMeaning(
                value.roles.detach().clone(),
                value.role_mask, **value.metadata(),
                constituents=tuple(owned(child) for child in value.constituents),
            )

        self.pending[reference] = (self.pending_step, owned(meaning).annotated(bindings=marks))

    def pending_meaning(self, reference, value):
        pending = self.pending.get(reference)
        return value if pending is None else pending[1]

    def write_pending_ids(self, destination):
        """The chunk journal tests membership, so no sort or packing is needed."""
        rows = self.entry_rows
        ids = torch.where(rows[:, E_SYMBOL] == _NONE, rows[:, E_TRANSIENT], rows[:, E_SYMBOL])
        valid = self.entry_live & rows[:, E_PENDING].bool() & (ids != _NONE)
        destination.fill_(-1)
        destination[:len(ids)].copy_(torch.where(valid, ids, -1))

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
        available = ~self.transient_used
        if not len(available):
            raise RuntimeError('identity transient id pool is empty')
        if requested is not None and isinstance(requested, int):
            # The introducing journal already owns this handle. Only
            # availability, not its address, depends on the live slab.
            from Meaning import require_sentence_tensor
            grant = available & (self.transient_ids == requested)
            require_sentence_tensor(grant.any(),
                'identity transient id pool exhausted or requested id already in use', RuntimeError)
            self.transient_used.logical_or_(grant)
            return requested
        if requested is not None:
            if torch.is_tensor(requested) and requested.ndim:
                raise ValueError("a requested transient must be scalar")
            available &= self.transient_ids == requested
        from BreakPacket import current
        packet = current()
        if packet is not None and getattr(packet, '_training_scope', None) is not None:
            grant = available & (available.long().cumsum(0) == 1)
            packet.require(grant.any(), 'identity transient id pool exhausted or requested id already in use',
                           RuntimeError)
            self.transient_used.logical_or_(grant)
            return torch.where(grant, self.transient_ids, -1).amax()
        # Cold callers need the integer immediately.
        first = available.long().argmax()
        free, index, identity = torch.stack((available.any().long(), first, self.transient_ids[first])).tolist()
        if not free:
            raise RuntimeError('identity transient id pool exhausted or requested id already in use')
        self.transient_used[index] = True
        return identity

    def _release_id(self, entry):
        links = getattr(self, '_binding_roots', None)
        identity = entry.transient if entry.transient is not None else entry.symbol
        if links is not None and identity is not None:
            links.release_identity(identity)
        if entry.transient is not None:
            self.transient_used[self.transient_ids == entry.transient] = False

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
                # A native value already entered through the RF or dense
                # pool. Publishing its reading must not also write a sparse
                # edge for a symbol owned by that pool.
                row = owner.symbol_seat(symbol)
                sigma = getattr(owner, 'order_zero', None)
                if sigma is not None and (
                        sigma.full_start <= row < sigma.full_start + sigma.n_candidates
                        or 0 <= row - getattr(sigma, 'rf_start', 0) < getattr(sigma, 'rf_capacity', 0)):
                    return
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

    def reference_codes(self, refs, identities, domain):
        seats = self.reference_seats(refs, identities, domain)
        return torch.where(seats >= 0, self.entry_rows[:, E_KEY][seats.clamp_min(0)], _NONE)

    def reference_seats(self, refs, identities, domain):
        """Resolve tagged STM references in parallel. -1 denotes no live seat.

        A candidate is a direct key. For occurrences, precedence is key,
        mention, then oldest actor event. An untagged identity must be unique.
        """
        from Memory import ParseFrontier as C
        first, second = refs.unbind(-2)
        candidate = second[..., 0] == C.IDENTITY_REF
        occurrence = (second[..., 0] == C.OCCURRENCE) | (first[..., 0] == C.OCCURRENCE)
        address = torch.where(candidate | (second[..., 0] == C.OCCURRENCE), second[..., 1], first[..., 1])
        base = self._codes.lookup(('ltm', domain, 0))
        # A read of an unknown domain cannot allocate a catalog entry.
        occurrence_code = address + base if base is not None else torch.full_like(address, _NONE)
        code = torch.where(candidate, address + self._codes.lookup(('candidate', 0)), occurrence_code)
        return self.resolve_seats(code, identities, candidate, occurrence)

    def resolve_seats(self, code, identities, candidate, occurrence):
        # At B=48 the event cross product alone can occupy hundreds of MiB.
        # Tile queries, never the time axis (first name and oldest event win).
        inputs = torch.broadcast_tensors(code, identities, candidate, occurrence)
        shape = inputs[0].shape
        tile = max(1, (1 << 21) // len(self.event_rows))
        if inputs[0].numel() <= tile:
            return self._resolve_tile(*inputs)
        tiles = zip(*(x.reshape(-1).split(tile) for x in inputs), strict=True)
        return torch.cat([self._resolve_tile(*part) for part in tiles]).reshape(shape)

    def _resolve_tile(self, code, identities, candidate, occurrence):
        rows = self.entry_rows
        def match(column, value):
            return self.entry_live & (rows[:, column] == value[..., None])
        direct = match(E_KEY, code)
        names = self.name_live & (self.name_rows[:, N_MENTION] == code[..., None])
        token = self.name_rows[:, N_TOKEN].index_select(0, names.byte().argmax(-1).reshape(-1)).view_as(code)
        named = match(E_KEY, token) & names.any(-1, keepdim=True)
        events = self.event_rows
        hit = (self.event_live & (events[:, V_ROLE] == 0)) & (events[:, V_CODE] == code[..., None])
        seats = events[:, V_SEAT].clamp(0, len(rows) - 1).expand_as(hit)
        # Membership is OR, including repeated seats with more than 255 hits.
        actors = torch.zeros_like(direct, dtype=torch.uint8)
        actors.scatter_reduce_(-1, seats, hit.byte(), 'amax')
        actors = self.entry_live & actors.bool()
        oldest = torch.where(actors, rows[:, E_BIRTH], _BIG).argmin(-1)
        found = torch.where(actors.any(-1), oldest, -1)
        found = torch.where(named.any(-1), named.byte().argmax(-1), found)
        found = torch.where(candidate, -1, found)
        found = torch.where(direct.any(-1), direct.byte().argmax(-1), found)
        identity = (match(E_NATIVE, identities) | match(E_SYMBOL, identities) | match(E_TRANSIENT, identities))
        unique = (identities >= 0) & (identity.sum(-1, dtype=torch.int32) == 1)
        return torch.where(candidate | occurrence, found, torch.where(unique, identity.byte().argmax(-1), -1))

    def journal_codes(self, identities):
        """Resolve journal mentions without first decoding their integer ids.

        Structural addresses are tuples. Only generic scalar aliases can
        override an integer identity. They use the same interner as token_of.
        """
        aliases = [(key, record[0]) for key, record in self._codes._generic.items()
                   if isinstance(key, int) and 0 < key <= _BIG]
        if not aliases:
            return self.identity_codes(identities)
        names, codes = identities.new_tensor(aliases).T
        direct = torch.where(identities[..., None] == names, codes, _NONE).amax(-1)
        return self.identity_codes(identities, direct)

    def identity_codes(self, identities, direct=None):
        """Resolve integer identities in parallel, including optional key aliases."""
        rows = self.entry_rows
        ids = identities[..., None]
        mask = self.entry_live & ((rows[:, E_NATIVE] == ids) | (rows[:, E_SYMBOL] == ids)
                                  | (rows[:, E_TRANSIENT] == ids)) & (ids != _NONE)
        result = torch.where(mask.sum(-1) == 1, torch.where(mask, rows[:, E_KEY], _NONE).amax(-1), _NONE)
        if direct is not None:
            hit = self.name_live & (self.name_rows[:, N_MENTION] == direct[..., None])
            result = torch.where(hit.any(-1), torch.where(hit, self.name_rows[:, N_TOKEN], _NONE).amax(-1), result)
            known = (self.entry_live & (rows[:, E_KEY] == direct[..., None])).any(-1)
            result = torch.where(known, direct, result)
        return result

    def token_codes(self, references):
        """Resolve one immutable batch against the live device tables.

        Direct keys and aliases win. Only an integer can name a native
        identity and only an occurrence can fall back to an actor event.
        """
        codes = [self._codes.lookup(ref) for ref in references]
        codes = self.entry_rows.new_tensor([_NONE if code is None else code for code in codes])
        integer = self.entry_rows.new_tensor([
            ref if isinstance(ref, int) and _NONE < ref <= _BIG else _NONE for ref in references])
        addressed = integer == _NONE
        seats = self.resolve_seats(codes, integer, torch.zeros_like(addressed), addressed)
        matches = self.entry_rows[:, E_KEY].index_select(0, seats.clamp_min(0))
        events = torch.where((seats >= 0) & (codes != _NONE), matches, _NONE)
        return torch.where(addressed, events, self.identity_codes(integer, codes))

    def tokens_for(self, references):
        """Materialize keys together only for the typed payload consumer."""
        # A typed caller can already hold the exact payload key. A
        # detached name, actor event or native id still needs resolution.
        result, unresolved = [], []
        for ref in references:
            if not self.entries:
                result.append(None)
                continue
            if self._codes.lookup(ref) is not None:
                if ref in self.entries:
                    result.append(ref)
                    continue
                name = self.names.get(ref)
                if name is not None and name.token in self.entries:
                    result.append(name.token)
                    continue
            elif not isinstance(ref, int):
                result.append(None)
                continue
            unresolved.append((len(result), ref))
            result.append(None)
        if unresolved:
            indices, aliases = zip(*unresolved)
            keys = self._decode('entry', self.token_codes(aliases).tolist())
            for i, key in zip(indices, keys, strict=True):
                result[i] = key
        return result

    def token_of(self, occurrence):
        if not isinstance(occurrence, int) and self._codes.lookup(occurrence) is None:
            return None
        return self.tokens_for((occurrence,))[0]

    def keep_access(self, reference, stream):
        """Mark an actual use at the kept close before another seat is opened."""
        key = self.token_of(reference)
        if key is not None:
            self._keep_access_key(key, stream)

    def _keep_access_key(self, key, stream):
        self.accesses.setdefault(key, {})[stream] = self.closes.get(stream, 0) + 1

    def _room(self, retain=()):
        """Free one seat at capacity by masked lexicographic argmin eviction."""
        rows, live = self.entry_rows, self.entry_live
        # A live entry requires a prior insertion, even after restore.
        if self._births < self.capacity or int(live.sum()) < self.capacity:
            return
        device = rows.device
        protected = [self._codes.lookup(key) for key in map(self.token_of, retain) if key is not None]
        protected = [code for code in protected if code is not None]
        candidates = live.clone()
        if protected:
            candidates &= ~torch.isin(rows[:, E_KEY], torch.tensor(protected, dtype=torch.long, device=device))
        clocks = self._access_clocks
        ticks, present = clocks._ticks, clocks._present
        codes = clocks._row_codes
        joined = (rows[:, E_KEY, None] == codes[None, :]) & (codes != _NONE)[None, :] & live[:, None]
        has = joined.any(1)
        at = joined.long().argmax(1)
        closes = self._close_ticks._values
        width = max(ticks.shape[1], closes.shape[0])
        ticks = torch.nn.functional.pad(ticks[at], (0, width - ticks.shape[1]))
        present = torch.nn.functional.pad(present[at] & has[:, None], (0, width - present.shape[1]))
        closes = torch.nn.functional.pad(closes, (0, width - closes.shape[0]))
        current = (present & (ticks > closes[None, :])).any(1).long()
        used = torch.where(present, ticks, -1).amax(1)
        when = rows[:, E_WHEN]
        since = when - torch.where(live, when, _NONE).amax()
        for key in (current, used, since):
            candidates &= key == torch.where(candidates, key, _BIG).amin()
        any_, seat = torch.stack((
            candidates.any().long(), torch.where(candidates, rows[:, E_BIRTH], _BIG).argmin())).tolist()
        if not any_:
            raise RuntimeError(f'MTM capacity {self.capacity} exhausted by pending definition operands')
        self._detach(self._entry_keys[seat])

    def _support(self, support):
        if any(type(row) is not int or not 0 <= row < self._first_transient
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
        rows = self.entry_rows
        # Masked match: unpromoted candidates of this order, in seat order.
        keys = self.live_keys((rows[:, E_ORDER] == _column(order)) & (rows[:, E_SYMBOL] == _NONE)
                              & (rows[:, E_PROMOTED] == 0))
        payload = [(key, dict.__getitem__(self.entries, key)) for key in keys]
        for key, entry in payload:
            if proportions(entry.support) == wanted:
                return key
        keys = [key for key, entry in payload
                if support_order(owner, entry.support, entry.order) == value_order]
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
        for key in self.live_keys(self.entry_rows[:, E_CANDIDATE] == 1):
            entry = dict.__getitem__(self.entries, key)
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
        members = self.member_references(entry, timeline=timeline)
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
        return self._record_key(key, occurrence, stream, kind=kind, order=order)

    def _record_key(self, key, occurrence, stream, *, kind=None, order=None):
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
        self._keep_access_key(key, stream)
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

    def _entry_in_window(self, entry, stream):
        mentions = entry.refinement.get('mentions', {})
        latest = max((count for member_stream, count in mentions.values()
                      if member_stream == stream), default=None)
        return latest is not None and self.closes.get(stream, 0) + 1 - latest <= self.horizon

    def in_window(self, reference, stream):
        if isinstance(reference, Token):
            return self._entry_in_window(reference, stream)
        key = self.token_of(reference)
        if key is None:
            return False
        return self._entry_in_window(self.entries[key], stream)

    def open(self, occurrence, *, kind, when, value, reading=None, native=None, pending=None, where=None,
             transient=None, retain=()):
        value = self._value(value)
        previous = self.reading_of(occurrence)
        if previous is not None:
            reading = previous
        pending = kind is None if pending is None else pending
        if type(pending) is not bool or (pending and kind not in (None, NULL_CONCEPT)):
            raise ValueError('a pending identity has no resolved kind other than the null concept')
        # A direct entry always wins over a mention or actor alias.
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
        self._detach(occurrence)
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
        return self._record_key(key, occurrence, stream, kind=kind, order=order)

    def bind(self, antecedent, occurrence, *, kind, when, value=None, reading=None, where=None):
        # Only named mentions and direct entries can be detached. An
        # actor at the same address owns an independent event, never the
        # mention being rebound. Do not resolve that timeline to discard it.
        token = self.token_of(antecedent)
        name = self.names.get(occurrence)
        previous_token = (occurrence if occurrence in self.entries else
                          None if name is None else name.token)
        if token is None:
            return self.open(occurrence, kind=kind, when=when, value=value, reading=reading, where=where)
        previous = self.reading_of(occurrence)
        if previous is not None:
            reading = previous
        if previous_token is not None and previous_token != token:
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
                for address, _ in self.names_of(token):
                    del self.names[address]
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
        for occurrence, _ in self.names_of(source):
            name = dict.__getitem__(self.names, occurrence)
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
        if not self.pending and not self.entries and not self.accesses:
            self.closes[stream] = self.closes.get(stream, 0) + 1
            return
        # The kept link normally initialized the access clock already.
        # If no request can expire, there are then no seats to discover.
        references = tuple(references)
        if ((not self.pending or self.pending_step <= self.horizon)
                and all(key in self.accesses for key in self.entries)):
            unclocked = ()
            resolved = self.tokens_for(references)
        else:
            expired = self.pending_live & (self.pending_step - self.pending_rows[:, P_STEP] > self.horizon)
            pending = self.ordered_codes('pending', expired)
            live = self.ordered_codes('entry', self.entry_live & (self.entry_rows[:, E_CANDIDATE] == 0))
            packed = torch.cat((pending, live, self.token_codes(references))).tolist()
            start = len(pending)
            end = start + len(live)
            for key in self._decode('pending', (v for v in packed[:start] if v != _NONE)):
                del self.pending[key]
            unclocked = self._decode('entry', (v for v in packed[start:end] if v != _NONE))
            resolved = self._decode('entry', packed[end:])
        count = self.closes.get(stream, 0) + 1
        self.closes[stream] = count
        for key in unclocked:
            self.accesses.setdefault(key, {stream: count})
        for reference, key in zip(references, resolved, strict=True):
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
            request_ids=tuple(self._request_ids()),
            request_next=self._request_start + len(self._request_shapes) - len(self._saved_slots),
            requests=tuple({k: snapshot(v) for k, v in self.request_payload(slot).items()}
                           for slot in self._request_ids()),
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
            self._reset_requests()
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
        if (any(type(identity) is not int or identity not in self.transient_ids.tolist() for identity in claimed)
                or len(claimed) != len(set(claimed))
                or any(entry.transient is not None for entry in entries.values() if entry.symbol is not None)
                or not torch.equal(used.cpu(), torch.tensor([int(identity) in claimed for identity in self.transient_ids], device='cpu'))):
            raise ValueError('identity checkpoint transient assignments are inconsistent')
        requests = state.get('requests', ())
        ids = list(state.get('request_ids', range(len(requests))))
        next_slot = state.get('request_next', len(requests))
        if (type(next_slot) is not int or next_slot < 0 or len(ids) != len(requests)
                or any(type(i) is not int or not 0 <= i < next_slot for i in ids)
                or ids != sorted(set(ids))):
            raise ValueError('invalid reference request handles')
        for request in requests:
            if not isinstance(request, dict) or set(request) != set(self._request_fields):
                raise ValueError('invalid reference request record')
            for value in request.values():
                if value is not None and (not torch.is_tensor(value) or not torch.isfinite(value).all()):
                    raise ValueError('invalid reference request payload')
        self._reset_requests()
        for request in requests:
            self.keep_request({key: value.to(self.entry_rows.device) for key, value in request.items()
                               if value is not None})
            if len(self._request_shapes) % self._request_capacity == 0:
                self.finish_requests()
        self.finish_requests()
        self._saved_slots, self._request_start = ids, next_slot
        self.transient_used.copy_(used)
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
        order = avail.long().argsort(descending=True, stable=True)
        packed = torch.where(
            avail.index_select(0, order),
            self.transient_ids.index_select(0, order),
            -1,
        )
        n_free = avail.sum()
        if device is not None:
            packed = packed.to(device=device)
            n_free = n_free.to(device=device)
        return packed, n_free
