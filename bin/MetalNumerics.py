"""Native Metal kernels for the radius, pair and activity computations that use binary64 on CPU."""
from functools import cache
from pathlib import Path

import torch


@cache
def shader(name):
    directory = Path(__file__).parent
    source = (directory / (name + '.metal')).read_text().replace(
        '#include "significand.metal"', (directory / 'significand.metal').read_text())
    return torch.mps.compile_shader(source)


@torch.library.custom_op('basicmodel::metal_pair_statistics', mutates_args=(), device_types='mps')
def pair_statistics(old: torch.Tensor, observation: torch.Tensor, value: torch.Tensor,
                    gathered: torch.Tensor, steps: torch.Tensor, penalty: torch.Tensor) -> torch.Tensor:
    result = old.new_empty((old.shape[0], 5))
    if result.numel():
        shader('pair_statistics').pair_statistics(result, old.contiguous(), observation.contiguous(),
            value.contiguous(), gathered.contiguous(), steps.contiguous(), penalty, threads=[len(old)])
    return result


@pair_statistics.register_fake
def _(old, observation, value, gathered, steps, penalty):
    return old.new_empty((old.shape[0], 5))


@torch.library.custom_op('basicmodel::metal_activity_update', mutates_args=(), device_types='mps')
def activity_update(current: torch.Tensor, increments: torch.Tensor) -> torch.Tensor:
    result = torch.empty_like(current, memory_format=torch.contiguous_format)
    if result.numel():
        shader('activity_update').activity_update(result, current.contiguous(), increments.contiguous(),
                                                   threads=[result.numel()])
    return result


@activity_update.register_fake
def _(current, increments):
    return torch.empty_like(current, memory_format=torch.contiguous_format)


@torch.library.custom_op('basicmodel::metal_reachable', mutates_args=(), device_types='mps')
def reachable(children: torch.Tensor, starts: torch.Tensor) -> torch.Tensor:
    """Follow two ordered links per node, with no frontier reads on the CPU."""
    seen = torch.empty_like(starts, memory_format=torch.contiguous_format)
    if seen.numel():
        queue = torch.empty_like(seen, dtype=torch.int32)
        shader('reachable').reachable(seen, queue, children.contiguous(), starts.contiguous(),
                                      starts.shape[1], threads=[starts.shape[0]])
    return seen


@reachable.register_fake
def _(children, starts):
    return torch.empty_like(starts, memory_format=torch.contiguous_format)
