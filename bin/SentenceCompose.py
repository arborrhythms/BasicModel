"""Eager sentence endings around fixed-shape numerical compose bricks."""
import torch
from torch._subclasses.fake_tensor import is_fake


def compile_word_brick(function, *, initial_phase=None, model=None):
    """Capture a fixed-shape word step; the sentence/optimizer boundary is eager."""
    import util
    backend = util.model_backend(model) if model is not None else util.TheCompileBackend
    if backend == 'none':
        return function
    backend = util._COMPILE_BACKENDS[0] if backend == 'auto' else backend
    from CompileGuard import guarded_compile
    from CompilerEffects import region_backend
    return guarded_compile(function, initial_phase=initial_phase,
                           backend=region_backend(model, backend), fullgraph=True, dynamic=False)


def cached_word_sources(fold, cache, positions, active, *, assume_missing=False):
    """Read the live part and whole folds at each stream's source position."""
    seen, *banks = cache
    streams = torch.arange(len(active), device=positions.device)
    cached = tuple(bank[positions, streams] for bank in banks)
    present = seen[positions, streams]
    missing = active & ~present
    if torch.compiler.is_compiling():
        fresh = torch.cond(missing.any(), lambda: fold(positions),
                           lambda: tuple(value.clone() for value in cached))
    elif assume_missing or bool(missing.any()):
        fresh = fold(positions)
    else:
        return cached, cache
    sources = tuple(torch.where(missing[:, None, None], value, prior)
                    for value, prior in zip(fresh, cached, strict=True))
    banks = tuple(bank.index_put((positions, streams), value)
                  for bank, value in zip(banks, sources, strict=True))
    return sources, (seen.index_put((positions, streams), present | active), *banks)


def select_streams(values, owners):
    """Gather each stream's complete tensor from the one of ``values`` that
    owns it (``owners`` ``[B]``), in one call."""
    bank = torch.stack(values)
    owners = owners.to(bank.device)
    return bank[owners, torch.arange(len(owners), device=owners.device)]


def select_padded(values, winners, *, fill=0):
    """Align feature extents once per value and gather each stream from its owner."""
    shape = tuple(max(sizes) for sizes in zip(*(value.shape for value in values), strict=True))
    aligned = []
    for value in values:
        padding = [n for d in reversed(range(1, value.ndim)) for n in (0, shape[d] - value.shape[d])]
        aligned.append(torch.nn.functional.pad(value, padding, value=fill) if any(padding) else value)
    return select_streams(aligned, winners)
