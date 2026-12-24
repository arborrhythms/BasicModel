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
    packet_overflow: torch.Tensor
    query: object = None
    examination: object = None

    def reset(self, mask):
        cache = self.cache
        cache = Cache(torch.where(mask[:, None, None, None], 0., cache.idea),
                      cache.ready & ~mask[:, None], cache.generation + mask.long())
        proposals = None if self.proposals is None else tuple(
            torch.where(mask.reshape(-1, *([1]*(x.ndim-1))), torch.zeros_like(x), x) for x in self.proposals)
        return self._replace(cache=cache, query=None if self.query is None else self.query.reset(mask),
                             examination=None if self.examination is None else self.examination.reset(mask),
                             overflow=self.overflow & ~mask, proposals=proposals,
                             bindings=torch.where(mask[:, None], -1, self.bindings))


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
    witness: tuple | None = None


def select_pool(mask, updated, original):
    """One atomic decision per stream, across every identity column."""
    return tuple(torch.where(mask.reshape(-1, *([1]*(x.ndim-1))), x, y)
                 for x, y in zip(updated, original, strict=True))


def start(tree, segments, pool=None, *, pin_tree=True):
    b, n = tree[C.ROWS].shape
    value = tree[C.BUFFER]
    cache = Cache(value.new_zeros(*value.shape, 2), torch.zeros_like(tree[C.ROWS], dtype=torch.bool),
                  torch.zeros_like(tree[C.DEPTH]))
    # Only the ordered-reading assessor consumes the complete syntax.
    # The pump publishes the idea and statistics independently.
    pinned = tuple(x.new_zeros(b, segments, *x.shape[1:]) for x in tree[:C.TYPES]) if pin_tree else ()
    return State(cache, pinned, value.new_zeros(b, segments, value.size(-1), 2),
                torch.zeros_like(tree[C.DEPTH], dtype=torch.bool), tree[C.DEPTH].new_zeros(b, 4),
                torch.full_like(tree[C.ROWS], -1),
                None if pool is None else tuple(x.clone() for x in pool),
                torch.zeros_like(tree[C.DEPTH], dtype=torch.bool))


def view(tree, cache):
    """Read-only Attention view. Preserve the lexical head alongside both idea poles."""
    if len(tree) == C.TYPES:
        from OrderContract import _resolve_tree_types
        order, category, reach = _resolve_tree_types(tree, with_reach=True)
        tree = (*tree, torch.stack((order, category), -1), reach)
    return (*tree[:C.IDEA], cache.idea, cache.ready)


def _publication_address(bank, generation, publish, write_if):
    """One destination per stream, shared by the whole tree and its idea."""
    n = bank.size(1)
    if write_if is None:
        return C.seat(n, generation, publish), None
    live = publish & write_if & (generation >= 0) & (generation < n)
    address = torch.arange(bank.size(0), device=bank.device) * n + generation.clamp(0, n - 1)
    return live, address


def _pin(bank, value, generation, publish, write_if=None):
    return _write_column(bank, value, *_publication_address(bank, generation, publish, write_if))


def _write_column(bank, value, live, address):
    if address is None:
        return torch.where(live.view(*live.shape, *([1] * (bank.ndim - 2))), value[:, None], bank)
    if torch.is_grad_enabled() or not bank.is_contiguous():
        raise RuntimeError("private WFF publication requires contiguous no-grad storage")
    flat = bank.flatten(0, 1)
    old = flat.index_select(0, address)
    update = torch.where(live.view(-1, *([1] * (value.ndim - 1))), value, old)
    flat.index_copy_(0, address, update)
    return bank


def evaluate(request: Request, state: State, codes, capacity, pool=None, scorer=None, composer=None, write_if=None, superposition=None, prepared=None) -> Effects:
    """Only an explicit read or a well-formed close can produce effects."""
    from OrderContract import rule_id
    syntax = request.syntax
    tree, generation, orders, well_formed = syntax[:4]
    cache = state.cache
    links = tree[C.CHILDREN]
    held = C.held(tree)
    valid = held & (orders >= 0)
    live = (generation == cache.generation) & (request.target.generation == generation)
    closing = live & request.close & well_formed
    target = torch.where(closing, C.at(tree), request.target.node)
    target = torch.where(live & (~request.close | well_formed), target, -1)
    from HostReads import free
    if free(target) and not ((target >= 0) | (request.rewritten >= 0)).any():
        return Effects(state, torch.zeros_like(state.published[:, 0]), closing, pool)
    # Swap can target an embedded pair. Invalidate that node and ancestors
    # only. A sibling's temporal receipt must remain paired with its cache.
    from TemporaryPools import BindSymbolLinks
    if syntax.reach is None:
        with torch.autocast(links.device.type, enabled=False):
            reach = BindSymbolLinks.closure(links)
    else:
        reach = syntax.reach
    changed = live & (request.rewritten >= 0)
    dirty = changed[:, None] & reach.gather(2, request.rewritten.clamp_min(0)[:,None,None].expand(
        -1, links.size(1), 1)).squeeze(-1).bool()
    # Later mentions may depend on a rewritten identity. Discard the
    # speculative transaction for just those streams, then recompile on demand.
    restart = (dirty & (state.bindings >= 0)).any(1)
    cache = cache._replace(ready=cache.ready & ~dirty & ~restart[:, None])
    slots = torch.where(restart[:, None], -1, state.bindings)
    reachable = C.gather(reach, target.clamp(0, links.size(1)-1)).bool()
    closing = closing & (reachable == held).all(1)
    target = torch.where(request.close & ~closing, -1, target)
    width = tree[C.BUFFER].size(-1)
    d = min(codes.size(-1), width)
    code = codes[:, :d][tree[C.ROWS].clamp(0, codes.size(0)-1)]
    op = code[..., :d] if d == width else torch.nn.functional.pad(code, (0, width-d))
    values = tree[C.BUFFER].clamp(0, 1)[..., None] * tree[C.TRUTH][:, :, None, :]
    overflow = state.overflow
    temporal = None
    binding = tree[C.RULE] == rule_id('bind')
    if pool is not None and scorer is not None:
        retained = (slots >= 0).any(1)
        private = select_pool(retained, state.proposals, pool)
        temporal = Temporal(binding, slots, tree[C.WHERE], tree[C.TRUTH],
                            orders, scorer, private, reachable, superposition)
    # A bind without an identity writer passes through both operand lanes.
    project = tree[C.RULE] == rule_id('project')
    f = Formula(links, op, tree[C.RULE] == rule_id('not'), valid, values, generation,
                None if composer is None else composer.weight, (binding | project) if temporal is None else project)
    address = Address(target, generation)
    # Reuse committed children privately. Understanding a target must still
    # own its one public receipt and its one local composition witness.
    work_cache = cache
    if prepared is not None and temporal is None:
        usable = (prepared.ready & ~cache.ready & valid & reachable & ~dirty
                  & (generation == prepared.generation)[:, None]
                  & (torch.arange(links.size(1), device=links.device) != target[:, None]))
        work_cache = Cache(torch.where(usable[..., None, None], prepared.idea, cache.idea),
                           cache.ready | usable, cache.generation)
    if (temporal is None and composer is not None and not torch.compiler.is_compiling()
            and not torch.is_grad_enabled() and not free(target)):
        from WffFrontier import plain_frontier
        result = plain_frontier(composer, f, address, work_cache, reachable)
    else:
        result = understand(f, address, work_cache, capacity=capacity, temporal=temporal,
                            reachable=reachable)
    overflow = overflow | result.overflow
    publish = closing & result.complete & ~overflow
    # Keep the successful WFF with its episode, including the lexical nodes.
    # One physical sentence address for every column of this immutable snapshot.
    destination = _publication_address(state.published, generation, publish, write_if)
    pinned = tuple(_write_column(bank, x, *destination) for bank, x in zip(state.pinned, tree))
    published = _write_column(state.published, result.idea, *destination)
    stats = torch.stack((closing, publish, target >= 0,
                         result.complete & (result.steps == 0)), 1).long()
    # Inactive addresses have no writes. The evaluator keeps the old
    # idea bank even for a stale request. Only the readiness mask depends
    # on its generation.
    result_cache = Cache(result.cache.idea, torch.where(live[:, None], result.cache.ready, state.cache.ready),
                         state.cache.generation)
    if prepared is not None and temporal is None:
        result_cache = Cache(torch.where(usable[..., None, None], cache.idea, result_cache.idea),
                             result_cache.ready & ~usable, cache.generation)
    work = state._replace(cache=result_cache, pinned=pinned, published=published,
                        packet_overflow=state.packet_overflow | overflow,
                        overflow=overflow, statistics=state.statistics + stats,
                        bindings=state.bindings if temporal is None else result.slots,
                        proposals=state.proposals if temporal is None else result.pool)
    committed = pool if temporal is None else select_pool(publish, result.pool, pool)
    witness = None
    if composer is not None:
        kids = C.gather(links, target.clamp_min(0))
        learned = result.complete & ~C.gather(cache.ready, target.clamp_min(0))
        learned &= (kids[:, 0] >= 0) & ~C.gather(binding | project | f.negate, target.clamp_min(0))
        witness = (C.gather(result.values, kids.clamp_min(0)), C.gather(op, target.clamp_min(0)),
                   kids[:, 1] >= 0, C.gather(values, target.clamp_min(0)), learned)
    return Effects(work, result.idea, publish, committed, witness)


def projection_basis(model, current, codes, width):
    from FieldProjection import seated_names
    names, live = seated_names(model._concept_owner()._concept_allocator, current.size(1), current)
    with torch.autocast(current.device.type, enabled=False):
        basis = codes[:, :width].float().clamp_min(0)
        basis = basis / basis.sum(-1, keepdim=True).clamp_min(1.e-8)
    return basis * (live & (names[:-1] >= 0))[:, None]


def projection(model, current, codes, idea, publish):
    """Only the final target reaches the physical concept inventory."""
    d = min(codes.size(-1), idea.size(1))
    with torch.autocast(current.device.type, enabled=False):
        evidence = (idea[:, :d].float().transpose(1,2) @ codes[:, :d].T).transpose(1,2)
    # The matrix product owns fresh storage. Mask before narrowing to
    # avoid a second inventory-sized result in local-learning rounds.
    if not torch.is_grad_enabled():
        return evidence.masked_fill_(~publish[:, None, None], 0.).to(current)
    return torch.where(publish[:, None, None], evidence.to(current), 0.)


def serial(before, tree, state, node, codes, composer=None):
    """Carry one serial edit in the same cache as an addressed WFF read.

    A leaf is a new receipt even if it reused a seat. A replacement or
    a swap dirties its ancestors in that stream only.
    """
    from OrderContract import rule_id
    from WffFrontier import incremental
    from TemporaryPools import BindSymbolLinks
    cache = state.cache
    links = tree[C.CHILDREN]
    held = C.held(tree)
    changed = (links != before[C.CHILDREN]).any(-1) | (tree[C.RULE] != before[C.RULE])
    changed |= (tree[C.ROWS] != before[C.ROWS]) | (tree[C.TIMELINE] != before[C.TIMELINE])
    changed |= (tree[C.BUFFER] != before[C.BUFFER]).any(-1) | (tree[C.TRUTH] != before[C.TRUTH]).any(-1)
    dirty = (BindSymbolLinks.closure(links).bool() & changed[:, None]).any(-1)
    leaf = held & (links[..., 0] < 0)
    values = tree[C.BUFFER].clamp(0, 1)[..., None] * tree[C.TRUTH][:, :, None, :]
    ready = (cache.ready & held & ~dirty) | leaf
    values = torch.where(leaf[..., None, None], values, cache.idea)
    width = values.size(-2)
    basis = codes[:, :width]
    op = torch.nn.functional.pad(basis[tree[C.ROWS].clamp(0, len(basis)-1)], (0, width-basis.size(1)))
    rule = tree[C.RULE]
    passthrough = (rule == rule_id('bind')) | (rule == rule_id('project'))
    formula = Formula(links, op, rule == rule_id('not'), held, values, cache.generation,
                      None if composer is None else composer.weight, passthrough)
    ready, values, _ = incremental(formula, node.clamp_min(0), node >= 0, ready, values)
    return state._replace(cache=Cache(values, ready, cache.generation))
