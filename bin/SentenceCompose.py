"""Eager sentence endings around fixed-shape numerical compose bricks."""
import torch
from torch._subclasses.fake_tensor import is_fake


def compile_word_brick(function, *, initial_phase=None):
    """Capture a fixed-shape word step; the sentence/optimizer boundary is eager."""
    import util
    backend = util.TheCompileBackend
    if backend == 'none':
        return function
    backend = util._COMPILE_BACKENDS[0] if backend == 'auto' else backend
    from CompileGuard import guarded_compile
    return guarded_compile(function, initial_phase=initial_phase,
                           backend=backend, fullgraph=True, dynamic=False)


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


def fork_perception(cache):
    """Give a compose trial fresh leaves, with an exact pullback to perception.

    Its backward can free the compose graph immediately. Only the single
    perception graph survives the first optimizer update for the second path
    and any batch-end answer objective.
    """
    leaves = {}
    def visit(value):
        if torch.is_tensor(value):
            if not value.requires_grad:
                return value
            key = id(value)
            if key not in leaves:
                leaves[key] = (value, value.detach().requires_grad_())
            return leaves[key][1]
        return type(value)(visit(item) for item in value)
    trial = visit(cache)
    def pullback():
        pairs = [(original, leaf.grad) for original, leaf in leaves.values()
                 if leaf.grad is not None]
        if pairs:
            originals, gradients = zip(*pairs)
            torch.autograd.backward(originals, gradients, retain_graph=True)
    def gradients(cost, parameters):
        """Read direct and perception gradients without touching .grad buffers."""
        from GradientDiagnostics import _sum_gradients
        pairs = tuple(leaves.values())
        measured = torch.autograd.grad(cost,
            (*parameters, *(leaf for _, leaf in pairs)), retain_graph=True, allow_unused=True)
        direct = measured[:len(parameters)]
        used = [(original, grad) for (original, _), grad in
                zip(pairs, measured[len(parameters):]) if grad is not None]
        if not used:
            return direct
        originals, cotangents = zip(*used)
        indirect = torch.autograd.grad(originals, parameters, grad_outputs=cotangents,
                                       retain_graph=True, allow_unused=True)
        return tuple(_sum_gradients(a, b) for a, b in zip(direct, indirect))
    pullback.gradients = gradients
    return trial, pullback


def select_streams(values, winners, *, batch_dim=0):
    """Gather each stream's complete tensor from its chosen path, in one call."""
    bank = torch.stack(values).movedim(batch_dim + 1, 1)
    winners = winners.to(bank.device)
    selected = bank[winners, torch.arange(len(winners), device=winners.device)]
    return selected.movedim(0, batch_dim)


def select_padded(values, winners, *, fill=0):
    """Align feature extents once per path and gather the selected streams."""
    shape = tuple(max(sizes) for sizes in zip(*(value.shape for value in values), strict=True))
    aligned = []
    for value in values:
        padding = [n for d in reversed(range(1, value.ndim)) for n in (0, shape[d] - value.shape[d])]
        aligned.append(torch.nn.functional.pad(value, padding, value=fill) if any(padding) else value)
    return select_streams(aligned, winners)


def select_paths(paths, winners):
    """Gather a complete nested tensor carry once per field, across all paths."""
    first = paths[0]
    if len(paths) == 1:
        return first
    if torch.is_tensor(first):
        if all(p is first for p in paths[1:]):
            return first
        if first.ndim == 0:
            raise ValueError('sentence state must retain its row dimension')
        return select_streams(paths, winners)
    if isinstance(first, tuple):
        return tuple(select_paths(values, winners) for values in zip(*paths, strict=True))
    if isinstance(first, dict):
        if any(path.keys() != first.keys() for path in paths[1:]):
            raise ValueError('sentence paths must have the same carry fields')
        return {name: select_paths([path[name] for path in paths], winners) for name in first}
    raise TypeError(f'unsupported sentence scratch state: {type(first).__name__}')


def select_rows(exploit, explore, wins):
    """Swap scratch tensor rows; no blended path and no model snapshot."""
    if torch.is_tensor(exploit):
        if exploit is explore:
            return exploit
        if exploit.ndim == 0:
            raise ValueError('sentence state must retain its row dimension')
        return torch.where(wins.reshape((-1,) + (1,) * (exploit.ndim - 1)),
                           explore, exploit)
    if isinstance(exploit, tuple):
        return tuple(select_rows(a, b, wins) for a, b in zip(exploit, explore))
    if isinstance(exploit, dict):
        return {k: select_rows(v, explore[k], wins) for k, v in exploit.items()}
    raise TypeError(f'unsupported sentence scratch state: {type(exploit).__name__}')


@torch.no_grad()
def kept_reading_plan(wins, paths, attention, fields, width):
    """Fixed actions and field visits for the winning stream of each reading."""
    actions = torch.where(wins[:, None], paths[-1], paths[0])
    reading = attention[0]
    if reading is not None:
        reading = type(reading)(*select_rows(reading, attention[-1], wins))
    reads = []
    if fields[0] is not None:
        left, right = fields[0].reads, fields[-1].reads
        exhausted = torch.full_like(actions[:, 0], width)
        for turn in range(max(len(left), len(right))):
            a = left[turn]['action'] if turn < len(left) else exhausted
            b = right[turn]['action'] if turn < len(right) else exhausted
            reads.append(torch.where(wins, b, a))
    return dict(actions=actions, attention=reading, field=reads)
