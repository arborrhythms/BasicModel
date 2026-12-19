"""Compile a read-only STM snapshot. Never attach or replace a grammatical node."""
from typing import NamedTuple

import torch
from Memory import STMChunks as C
from WffFrontier import Cache, Formula, Address, Temporal, understand
from WffRound import Syntax


class State(NamedTuple):
    cache: Cache
    pinned: tuple
    published: torch.Tensor
    overflow: torch.Tensor
    statistics: torch.Tensor
    bindings: torch.Tensor
    proposals: tuple | None

    def reset(self, mask):
        cache = self.cache
        cache = Cache(torch.where(mask[:, None, None, None], 0., cache.idea),
                      cache.ready & ~mask[:, None], cache.generation + mask.long())
        return self._replace(cache=cache, bindings=torch.where(mask[:, None], -1, self.bindings))


class Request(NamedTuple):
    syntax: Syntax
    target: Address
    close: torch.Tensor
    rewritten: torch.Tensor  # changed physical node or -1


class Effects(NamedTuple):
    state: State
    idea: torch.Tensor
    publish: torch.Tensor
    pool: tuple | None


def select_pool(mask, updated, original):
    """One atomic decision per stream, across every identity column."""
    return tuple(torch.where(mask.reshape(-1, *([1]*(x.ndim-1))), x, y)
                 for x, y in zip(updated, original, strict=True))


def start(tree, segments, pool=None):
    b, n = tree[C.ROWS].shape
    value = tree[C.BUFFER]
    cache = Cache(value.new_zeros(*value.shape, 2), torch.zeros_like(tree[C.ROWS], dtype=torch.bool),
                  torch.zeros_like(tree[C.DEPTH]))
    pinned = tuple(x.new_zeros(b, segments, *x.shape[1:]) for x in tree)
    return State(cache, pinned, value.new_zeros(b, segments, value.size(-1), 2),
                torch.zeros_like(tree[C.DEPTH], dtype=torch.bool), tree[C.DEPTH].new_zeros(b, 4),
                torch.full_like(tree[C.ROWS], -1),
                None if pool is None else tuple(x.clone() for x in pool))


def view(tree, cache):
    """Read-only Attention view. Preserve the lexical head alongside both idea poles."""
    tree = list(tree)
    value = tree[C.BUFFER]
    plus, minus = cache.idea.unbind(-1)
    summary = (value + plus + minus.roll(1, -1)) / 3
    tree[C.BUFFER] = torch.where(cache.ready[..., None], summary.to(value), value)
    return tuple(tree)


def evaluate(request: Request, state: State, codes, capacity, pool=None, scorer=None) -> Effects:
    """Only an explicit read or a well-formed close can produce effects."""
    from OrderContract import rule_id
    syntax = request.syntax
    tree, generation, orders, well_formed = syntax
    cache = state.cache
    links = tree[C.CHILDREN]
    valid = C.held(tree) & (orders >= 0)
    live = (generation == cache.generation) & (request.target.generation == generation)
    closing = live & request.close & well_formed
    target = torch.where(closing, C.at(tree), request.target.node)
    target = torch.where(live & (~request.close | well_formed), target, -1)
    # Swap can target an embedded pair. Invalidate that node and ancestors
    # only. A sibling's temporal receipt must remain paired with its cache.
    from TemporaryPools import BindSymbolLinks
    with torch.autocast(links.device.type, enabled=False):
        reach = BindSymbolLinks.closure(links)
    changed = live & (request.rewritten >= 0)
    dirty = changed[:, None] & reach.gather(2, request.rewritten.clamp_min(0)[:,None,None].expand(
        -1, links.size(1), 1)).squeeze(-1).bool()
    # Later mentions may depend on a rewritten identity. Discard the
    # speculative transaction for just those streams, then recompile on demand.
    restart = (dirty & (state.bindings >= 0)).any(1)
    cache = cache._replace(ready=cache.ready & ~dirty & ~restart[:, None])
    slots = torch.where(restart[:, None], -1, state.bindings)
    reachable = C.gather(reach, target.clamp(0, links.size(1)-1)).bool()
    closing = closing & (reachable == C.held(tree)).all(1)
    target = torch.where(request.close & ~closing, -1, target)
    code = codes[tree[C.ROWS].clamp(0, codes.size(0)-1)]
    d = min(code.size(-1), tree[C.BUFFER].size(-1))
    op = torch.nn.functional.pad(code[..., :d], (0, tree[C.BUFFER].size(-1)-d))
    values = tree[C.BUFFER].clamp(0, 1)[..., None] * tree[C.TRUTH][:, :, None, :]
    overflow = state.overflow
    temporal = None
    binding = tree[C.RULE] == rule_id('bind')
    if pool is not None:
        retained = (slots >= 0).any(1)
        private = select_pool(retained, state.proposals, pool)
        temporal = Temporal(binding, slots, tree[C.WHERE], tree[C.TRUTH],
                            orders, scorer, private, reachable)
    else:
        valid &= ~binding
    f = Formula(links, op, tree[C.RULE] == rule_id('not'), valid, values, generation)
    result = understand(f, Address(target, generation), cache, capacity=capacity,
                        temporal=temporal)
    overflow = overflow | result.overflow
    publish = closing & result.complete & ~overflow
    # Keep the successful WFF with its episode, including the lexical nodes.
    pinned = tuple(C.write(bank, generation, x, publish) for bank, x in zip(state.pinned, tree))
    published = C.write(state.published, generation, result.idea, publish)
    stats = torch.stack((closing, publish, target >= 0,
                         result.complete & (result.steps == 0)), 1).long()
    result_cache = Cache(torch.where(live[:, None,None,None], result.cache.idea, state.cache.idea),
                         torch.where(live[:, None], result.cache.ready, state.cache.ready),
                         state.cache.generation)
    work = state._replace(cache=result_cache, pinned=pinned, published=published,
                        overflow=overflow, statistics=state.statistics + stats,
                        bindings=state.bindings if temporal is None else result.slots,
                        proposals=result.pool)
    committed = None if pool is None else select_pool(publish, result.pool, pool)
    return Effects(work, result.idea, publish, committed)


def projection(model, current, codes, idea, publish):
    """Only the final target reaches the physical concept inventory."""
    d = min(codes.size(-1), idea.size(1))
    from FieldProjection import seated_names
    names, live = seated_names(model._concept_owner()._concept_allocator, current.size(1), current)
    with torch.autocast(current.device.type, enabled=False):
        basis = codes[:, :d].float().clamp_min(0)
        basis = basis / basis.sum(-1, keepdim=True).clamp_min(1.e-8)
        evidence = (idea[:, :d].float().transpose(1,2) @ basis.T).transpose(1,2)
    allowed = publish[:, None] & live[None] & (names[:-1] >= 0)[None]
    return torch.where(allowed[..., None], evidence.to(current), 0.)
