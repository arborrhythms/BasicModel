"""Read-only round indices. Compiled graphs own their constants directly."""
from functools import lru_cache

import torch


@lru_cache(maxsize=128)
def _range(start, stop, device):
    # An evaluation cache entry can later be saved for backward.
    # A recording Page returns unmaterialized placeholders. Caching one
    # both leaks it into later bricks and changes arange to an input port
    # on replay. Materialize once outside that recorder, even on a cold miss.
    from contextlib import nullcontext
    from torch.utils._python_dispatch import _get_current_dispatch_mode, _pop_mode_temporarily
    mode = _get_current_dispatch_mode()
    outside = _pop_mode_temporarily if getattr(mode, 'records_page', False) else nullcontext
    with outside(), torch.inference_mode(False):
        return torch.arange(start, stop, device=device)


def index_range(stop, device, start=0):
    if torch.compiler.is_compiling() or stop - start > 65536:
        return torch.arange(start, stop, device=device)
    return _range(start, stop, device)


def as_index(value, device):
    if torch.is_tensor(value):
        return value.to(device=device, dtype=torch.long)
    return torch.as_tensor(value, device=device, dtype=torch.long)


@lru_cache(maxsize=64)
def _indices(values, device, dtype):
    # Immutable Python data. No recorded uninitialized tensor may escape
    # into a later page, even on the first (cold) admission.
    from contextlib import nullcontext
    from torch.utils._python_dispatch import _get_current_dispatch_mode, _pop_mode_temporarily
    mode = _get_current_dispatch_mode()
    outside = _pop_mode_temporarily if getattr(mode, 'records_page', False) else nullcontext
    with outside(), torch.inference_mode(False):
        return torch.tensor(values, dtype=dtype, device='cpu').to(device, non_blocking=True)


def static_indices(values, device, dtype=torch.long):
    """Bounded read-only index tables for repeated host catalog layouts."""
    if torch.compiler.is_compiling() or len(values) > 65536:
        return torch.tensor(values, device='cpu', dtype=dtype).to(device, non_blocking=True)
    return _indices(tuple(values), device, dtype)


def row_table(owner, key, values, device, dtype=torch.long):
    """Keep just the last static layout per owner and use site."""
    if torch.compiler.is_compiling() or not hasattr(owner, '__dict__'):
        return torch.tensor(values, device=device, dtype=dtype)
    layout = (tuple(values), device, dtype)
    cache = owner.__dict__.setdefault('_round_tables', {})
    entry = cache.get(key)
    if entry is None or entry[0] != layout:
        with torch.inference_mode(False):
            entry = cache[key] = (layout, torch.tensor(values, device=device, dtype=dtype))
    return entry[1]


def choose_each(active, new, old):
    """``torch.where(active, new, old)`` for each pair under one scalar
    ``active``. A carry the step returned untouched is kept as it is."""
    return tuple(b if a is b else torch.where(active, a, b) for a, b in zip(new, old, strict=True))
