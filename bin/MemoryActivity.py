"""The common bounded activity of an idea or a relation."""
from dataclasses import dataclass
import math
import torch


@dataclass(frozen=True)
class Activity:
    default: float = .5
    step: float = .1
    decay: float = .9
    promotion: float = .9

    def __post_init__(self):
        if any(not math.isfinite(value) or not 0 <= value <= 1
               for value in (self.default, self.step, self.decay, self.promotion)):
            raise ValueError('activity parameters must be finite and in [0, 1]')

    @classmethod
    def from_xml(cls):
        from util import TheXMLConfig
        return cls(*(float(TheXMLConfig.get('architecture.activity' + name, default=value))
                     for name, value in (('Default', .5), ('Step', .1),
                                         ('Decay', .9), ('Promotion', .9))))


@dataclass(frozen=True)
class ReadEffect:
    count: int = 0
    written: bool = False


@torch.no_grad()
def written(store, row, surprise=-1.):
    if not math.isfinite(float(surprise)) or not (surprise == -1. or 0 <= surprise <= 1.):
        raise ValueError('write surprise must be unknown or in [0, 1]')
    val = store.activity_config.default if surprise < 0 else surprise
    store.activity[row] = val
    if hasattr(store, '_record_host_scalar'):
        store._record_host_scalar('activity', '_activity_host_cache', row, val)


@torch.no_grad()
def accessed(store, rows):
    if type(rows) is int:
        rows = (rows,)
    elif isinstance(rows, range) or (isinstance(rows, (list, tuple)) and all(type(row) is int for row in rows)):
        rows = sorted(set(rows))
    else:
        rows = torch.as_tensor(rows, device=store.activity.device, dtype=torch.long).reshape(-1).unique().tolist()
    journal = _reads
    if journal is not None:
        reads = journal.setdefault(_stream, {})
        for row in rows:
            previous = reads.get((store,row),ReadEffect())
            reads[store,row] = ReadEffect(previous.count+1, previous.written)
    else:
        apply({None: {(store,int(row)): ReadEffect(1) for row in rows}})


def _ltm_write_owner_for(store):
    from Memory import LTM0, StagedIdeas
    if not getattr(store, '_writes_deferred', False):
        return None, False
    if isinstance(store, LTM0) and not isinstance(store, StagedIdeas):
        return store, False
    owner_ref = store.__dict__.get('_ltm_write_owner')
    owner = None if owner_ref is None else owner_ref()
    if owner is not None and not isinstance(owner, StagedIdeas):
        return owner, True
    return None, False


@torch.no_grad()
def decay(store, rows):
    ltm_owner, is_parts = _ltm_write_owner_for(store)
    if ltm_owner is not None:
        ltm_owner.queue_write('activity', 'decay', rows, is_parts=is_parts)
        return
    rows = torch.as_tensor(rows, device=store.activity.device, dtype=torch.long).reshape(-1)
    values = store.activity[rows]
    store.activity[rows] = torch.where(values == 1, values, values * store.activity_config.decay)


from contextlib import contextmanager
from functools import wraps

_reads = None
_stream = None


def deferred():
    return _reads is not None


def snapshot():
    journal = _reads
    return None if journal is None else {stream: dict(reads) for stream, reads in journal.items()}


def restore(saved):
    if saved is None:
        return
    journal = _reads
    if journal is None:
        apply(saved)
    else:
        journal.clear()
        journal.update({stream: dict(reads) for stream, reads in saved.items()})


def select(states, winners):
    if all(state is None for state in states):
        return None
    selected = {}
    choices = winners.tolist() if torch.is_tensor(winners) else winners
    for stream, choice in enumerate(choices):
        state = states[choice] or {}
        if stream in state:
            selected[stream] = dict(state[stream])
    # A batch-wide read is performed once if any selected path used it.
    common = {}
    for choice in set(choices):
        for key, effect in (states[choice] or {}).get(None, {}).items():
            previous = common.get(key,ReadEffect())
            common[key] = ReadEffect(max(previous.count,effect.count), previous.written or effect.written)
    if common:
        selected[None] = common
    return selected


@torch.no_grad()
def _apply_store_effects(store, counts, *, encounters=None, promotions=None):
    from Memory import LTM0
    rows = list(counts)
    effects = list(counts.values())
    at = torch.tensor(rows, device=store.activity.device, dtype=torch.long)
    current = store.activity.index_select(0, at)
    written = torch.tensor([effect.written for effect in effects], device=at.device)
    increments = torch.tensor([effect.count * store.activity_config.step for effect in effects],
                              dtype=torch.float64, device='cpu')
    if at.device.type == 'mps':
        from MetalNumerics import activity_update
        updated = activity_update(current.float(), increments.view(torch.long).to(at.device)).to(current.dtype)
    else:
        updated = torch.fmin(current.double() + increments.to(at.device),
                             current.new_ones((), dtype=torch.float64)).to(current.dtype)
    add = torch.tensor([bool(effect.count) or not effect.written for effect in effects], device=at.device)
    store.activity.index_copy_(0, at, torch.where(add, updated, current))
    if isinstance(store, LTM0) and store.owner() is not None:
        keep = ((current != 1.) | written).tolist()
        for just_written in (False, True):
            group = [row for row, effect, retained in zip(rows, effects, keep, strict=True)
                     if retained and effect.written == just_written]
            if group:
                if promotions is not None and encounters is not None:
                    promotions.append((encounters[store, group[0]], store, just_written, group))
                else:
                    _promote(store, group, written_now=just_written)


@torch.no_grad()
def apply(journal):
    stores = {}
    encounters = {}
    for reads in journal.values():
        for (store, row), effect in reads.items():
            counts = stores.setdefault(store, {})
            previous = counts.get(row, ReadEffect())
            counts[row] = ReadEffect(previous.count + effect.count, previous.written or effect.written)
            encounters.setdefault((store, row), len(encounters))
    # Consolidation can allocate shared concept names. Its groups therefore
    # keep their original first encounter across stores.
    promotions = []
    for store, counts in stores.items():
        ltm_owner, is_parts = _ltm_write_owner_for(store)
        if ltm_owner is not None:
            ltm_owner.queue_write('activity', 'apply_effects', dict(counts), is_parts=is_parts)
            continue
        _apply_store_effects(store, counts, encounters=encounters, promotions=promotions)
    for _, store, written_now, rows in sorted(promotions, key=lambda group: group[0]):
        _promote(store, rows, written_now=written_now)


def _promote(store, rows, *, written_now=False):
    from Memory import LTM0
    if isinstance(store, LTM0) and store.owner() is not None:
        from MemoryConsolidation import consolidate
        consolidate(store.owner(), store, rows=rows, written_now=written_now)


def written_complete(store, rows):
    journal = _reads
    if journal is None:
        ltm_owner, is_parts = _ltm_write_owner_for(store)
        if ltm_owner is not None:
            ltm_owner.queue_write('activity', 'written_complete', rows, is_parts=is_parts)
            return
        _promote(store, rows, written_now=True)
    else:
        for row in rows:
            reads = journal.setdefault(_stream, {})
            key = store,int(row)
            previous = reads.get(key,ReadEffect())
            reads[key] = ReadEffect(previous.count, True)


def trial_activity(*, commit=False):
    """Forkable read effects, committed only with the selected whole path."""
    def decorate(function):
        @wraps(function)
        def run(*args, **kwargs):
            global _reads
            if deferred():
                return function(*args, **kwargs)
            previous = _reads
            _reads = {}
            try:
                result = function(*args, **kwargs)
                selected = snapshot()
            finally:
                _reads = previous
            if commit:
                apply(selected)
            return result
        return run
    return decorate


def read_stream(name='row', *, attribute=None):
    """Attribute a read to the stream whose selected path consumes it."""
    def decorate(function):
        @wraps(function)
        def run(*args, **kwargs):
            global _stream
            stream = getattr(args[0], attribute) if attribute else kwargs.get(name, _stream)
            previous = _stream
            _stream = stream
            try:
                return function(*args, **kwargs)
            finally:
                _stream = previous
        return run
    return decorate
