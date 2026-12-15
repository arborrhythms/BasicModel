"""Read-only round indices. Compiled graphs own their constants directly."""
from functools import lru_cache

import torch


@lru_cache(maxsize=128)
def _range(start, stop, device):
    # An evaluation cache entry can later be saved for backward.
    with torch.inference_mode(False):
        return torch.arange(start, stop, device=device)


def index_range(stop, device, start=0):
    if torch.compiler.is_compiling() or stop - start > 65536:
        return torch.arange(start, stop, device=device)
    return _range(start, stop, device)


def as_index(value, device):
    if torch.is_tensor(value):
        return value.to(device=device, dtype=torch.long)
    return torch.as_tensor(value, device=device, dtype=torch.long)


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
