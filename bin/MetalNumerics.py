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


@torch.library.custom_op('basicmodel::occupied_match', mutates_args=(), device_types='mps')
def occupied_match(keys: torch.Tensor, values: torch.Tensor, occupied: torch.Tensor,
                   names: torch.Tensor, bank: torch.Tensor, orders: torch.Tensor,
                   source_orders: torch.Tensor) -> torch.Tensor:
    """Distances for detached observations against a single shared bank."""
    if (keys.ndim != 2 or values.ndim != 3 or keys.size(1) != values.size(2)
            or occupied.shape != values.shape[:2] or bank.shape != keys.shape[:1]
            or orders.shape != keys.shape[:1]):
        raise ValueError("occupied_match requires aligned STM slots and bank coordinates")
    names = names.expand_as(occupied)
    source_orders = source_orders.expand_as(occupied)
    result = values.new_empty((*occupied.shape, len(keys)), dtype=torch.float32)
    if result.numel():
        shader('occupied_match').occupied_match(
            result, keys.float().contiguous(), values.float().contiguous(), occupied.bool().contiguous(),
            names.long().contiguous(), bank.long().contiguous(), orders.long().contiguous(),
            source_orders.long().contiguous(), values.size(-1), threads=[len(keys), occupied.numel()])
    return result


@occupied_match.register_fake
def _(keys, values, occupied, names, bank, orders, source_orders):
    return values.new_empty((*occupied.shape, len(keys)), dtype=torch.float32)
