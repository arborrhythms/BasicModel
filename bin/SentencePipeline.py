"""One functional wave of the previous sentence choice alongside the next AC.

The syntax arena owns the addresses. This carry contains no grammar, stochastic
choice, or credit tape. The wave can only depend on tick-entry tensors.
"""
from typing import NamedTuple

import torch

from Memory import STMChunks as C
from OrderContract import rule_id
from WffFrontier import Cache, compose


class Pipeline(NamedTuple):
    tick: torch.Tensor
    previous: torch.Tensor
    cache: Cache

    def reset(self, lanes):
        c = self.cache
        return Pipeline(self.tick, self.previous.masked_fill(lanes, -1),
                        Cache(c.idea.masked_fill(lanes[:, None, None, None], 0.),
                              c.ready & ~lanes[:, None], c.generation + lanes.long()))


class Wave(NamedTuple):
    tick: torch.Tensor
    operation: torch.Tensor
    previous: torch.Tensor
    completed: torch.Tensor
    idea: torch.Tensor


def start(tree):
    tick = torch.zeros_like(tree[C.DEPTH])
    value = tree[C.BUFFER]
    return Pipeline(tick, torch.full_like(tick, -1),
                    Cache(value.new_zeros(*value.shape, 2),
                          torch.zeros_like(tree[C.ROWS], dtype=torch.bool), torch.zeros_like(tick)))


def descend(p, tree, codes, active, weight=None):
    """Read committed children only. Leaves are already present at tick entry."""
    op = torch.where(active, p.tick, -1)
    previous = torch.where(active, p.previous, -1)
    held = C.held(tree) & (previous >= 0)[:, None]
    links = tree[C.CHILDREN]
    n = links.size(1)
    left, right = links.clamp(0, n-1).unbind(-1)
    valid = ((links >= -1) & (links < n)).all(-1) & held
    leaf = (links == -1).all(-1) & valid
    pair = links[..., 1] >= 0
    ready = (p.cache.ready & valid) | leaf
    parents = (valid & (links[..., 0] >= 0) & ready.gather(1, left)
               & (~pair | ready.gather(1, right)))
    fresh = ~p.cache.ready & (leaf | parents)
    data = tree[C.BUFFER].clamp(0, 1)[..., None] * tree[C.TRUTH][:, :, None, :]
    values = torch.where(leaf[..., None, None], data, p.cache.idea)
    width = data.size(-2)
    basis = codes[:, :width]
    code = basis[tree[C.ROWS].clamp(0, len(basis)-1)]
    if basis.size(1) < width:
        code = torch.nn.functional.pad(code, (0, width-basis.size(1)))
    rule = tree[C.RULE]
    a = C.gather(values, left)
    result = compose(a, C.gather(values, right), code, pair, rule == rule_id('not'), weight)
    identity = (rule == rule_id('bind')) | (rule == rule_id('project'))
    result = torch.where(identity[..., None, None], a, result)
    return Wave(p.tick, op, previous, fresh, torch.where(leaf[..., None, None], data, result))


def commit(p, wave, before, after, active):
    """Publish once at the boundary. An edit wins over a stale completion."""
    from TemporaryPools import BindSymbolLinks
    dirty = ((before[C.CHILDREN] != after[C.CHILDREN]).any(-1)
             | (before[C.RULE] != after[C.RULE]) | (before[C.ROWS] != after[C.ROWS])
             | (before[C.TIMELINE] != after[C.TIMELINE])
             | (before[C.BUFFER] != after[C.BUFFER]).any(-1)
             | (before[C.TRUTH] != after[C.TRUTH]).any(-1))
    reach = after[C.REACH] if len(after) > C.REACH else BindSymbolLinks.closure(after[C.CHILDREN]).bool()
    invalid = (reach & dirty[:, None]).any(-1) | ~C.held(after)
    keep = ~(active[:, None] & invalid)
    ready = (p.cache.ready | wave.completed) & keep
    idea = torch.where((wave.completed & keep)[..., None, None], wave.idea, p.cache.idea)
    return Pipeline(p.tick + 1, torch.where(active, wave.operation, p.previous),
                    Cache(idea, ready, p.cache.generation))
