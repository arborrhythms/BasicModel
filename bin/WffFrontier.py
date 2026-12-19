"""A bounded, functional STM interpreter. No graph inventory on the node axis."""
from typing import NamedTuple
import torch


class Formula(NamedTuple):
    children: torch.Tensor     # B,N,2, negative one is absent
    operator: torch.Tensor     # B,N,D, operator concept code
    negate: torch.Tensor       # B,N
    valid: torch.Tensor        # B,N, local type and arity checks
    values: torch.Tensor       # B,N,D,2
    generation: torch.Tensor   # B


class Cache(NamedTuple):
    idea: torch.Tensor
    ready: torch.Tensor
    generation: torch.Tensor

    @classmethod
    def empty(cls, formula):
        return cls(torch.zeros_like(formula.values), torch.zeros_like(formula.valid), formula.generation)


class Address(NamedTuple):
    node: torch.Tensor
    generation: torch.Tensor


class Result(NamedTuple):
    cache: Cache
    idea: torch.Tensor
    complete: torch.Tensor
    steps: torch.Tensor
    overflow: torch.Tensor
    slots: torch.Tensor | None = None
    pool: tuple | None = None


class Temporal(NamedTuple):
    """Only the evaluated occurrences may propose temporal identity edges."""
    bind: torch.Tensor
    slots: torch.Tensor
    where: torch.Tensor
    truth: torch.Tensor
    orders: torch.Tensor
    scorer: object
    pool: tuple
    reachable: torch.Tensor


class Bindings(NamedTuple):
    """K declarations per stream, keyed by lexical name within the declaring subtree."""
    name: torch.Tensor         # B,K
    declaration: torch.Tensor  # B,K node IDs
    uses: torch.Tensor         # B,N name or -1
    domain: torch.Tensor       # B,K,alternatives,D,2
    weight: torch.Tensor       # B,K,alternatives, zero for absent
    quantifier: torch.Tensor   # B,K 0 prior, 1 exists, 2 universal


def take(bank, index):
    b = torch.arange(bank.size(0), device=index.device)
    return bank[b.reshape(-1, *([1]*(index.ndim-1))), index]


def compose(left, right, code, pair, negate):
    """One diagonal Sigma/Pi bank conditioned by the operator's concept.
    Positive role weights sum to 3/4. The remaining 1/4 is the
    conjunction of both ports. Unary NOT exchanges only the body lanes.
    """
    key = code.clamp(0, 1)[..., None]
    sigma = (.5 + .125*key)*left + (.25 - .125*key)*right
    product = left * right
    unary = torch.where(negate[..., None, None], left.flip(-1), left * (.5 + .5*key))
    return torch.where(pair[..., None, None], sigma + .25*product, unary)


class Routes(NamedTuple):
    closed: torch.Tensor
    valid: torch.Tensor
    overflow: torch.Tensor
    reach: torch.Tensor
    leaves: torch.Tensor
    left: torch.Tensor
    right: torch.Tensor
    mass: torch.Tensor
    quantifier: torch.Tensor


def routes(f, env, capacity):
    """Local mixed-radix assignments. Project parent digits to each child's
    independent basis. Eliminated digits are broadcast at the LCA.
    """
    from TemporaryPools import BindSymbolLinks
    b, n = f.valid.shape
    ids = torch.arange(n, device=f.valid.device)
    links = f.children.clamp(-1, n-1)
    with torch.autocast(f.values.device.type, enabled=False):
        reach = BindSymbolLinks.closure(links).float()
        scope = take(reach, env.declaration.clamp(0, n-1)).bool()
        declared = (env.declaration >= 0) & (env.declaration < n)
        visible = (env.uses[..., None] == env.name[:, None]) & scope.transpose(1, 2)
        visible &= declared[:, None] & (env.uses >= 0)[..., None]
        # Innermost visible declaration has the smallest subtree.
        nearest = torch.where(visible, scope.sum(-1)[:, None], n+1).argmin(-1)
        use = visible & (torch.arange(visible.size(2), device=ids.device) == nearest[..., None])
        counts = reach @ use.float()
    below = counts > 0
    external = below & ~reach.gather(2, env.declaration.clamp(0,n-1)[:, None].expand_as(counts)).bool()
    full = below & (counts == use.sum(1)[:, None])
    # Logical quantifiers reduce at their explicit scope boundary.
    full = torch.where((env.quantifier != 0)[:, None],
                       below & ~external, full)
    child_full = take(full, links.clamp_min(0)) & (links >= 0)[..., None]
    live = below & ~child_full.any(2)
    eliminate = live & full
    sizes = (env.weight > 0).sum(-1)
    radix = torch.where(live, sizes[:, None].clamp_min(1), 1)
    # Saturate prefix products before integer overflow.
    prefix = radix.float().cumprod(-1).clamp_max(capacity+1).long()
    stride = torch.cat((torch.ones_like(prefix[..., :1]), prefix[..., :-1]), -1)
    grid = torch.arange(capacity, device=ids.device)
    digits = (grid[:, None] // stride[:, :, None]) % radix[:, :, None]
    # Compact positive masses without choosing a single referent.
    weights, order = env.weight.sort(-1, descending=True)
    weight = weights[:, None].expand(-1, n, -1, -1).gather(
        3, digits.transpose(-1, -2).clamp_max(weights.size(-1)-1)).transpose(-1, -2)
    mass = torch.where(eliminate[:, :, None], weight, 1.).prod(-1)
    keep = live & ~eliminate
    same = ((digits[:, :, :, None] == digits[:, :, None]) | ~keep[:, :, None, None]).all(-1)
    allowed = grid < prefix[..., -1:]
    mass = mass[:, :, None] * (same & allowed[:, :, None])
    mass = mass / mass.sum(-1, keepdim=True).clamp_min(1.e-20)
    def route(side):
        index = links[..., side].clamp_min(0)
        factors = take(stride * keep, index)
        return (digits * factors[:, :, None]).sum(-1).clamp_max(capacity-1)
    lanes = torch.arange(b, device=ids.device)[:, None, None]
    choice = digits.gather(-1, nearest[..., None, None].expand(-1,-1,capacity,1)).squeeze(-1)
    which = order[lanes, nearest[..., None], choice.clamp_max(weights.size(-1)-1)]
    bound = env.domain[lanes, nearest[..., None], which]
    leaves = torch.where(use.any(-1)[..., None,None,None], bound, f.values[:, :, None])
    valid = (env.uses < 0) | (use & (sizes[:, None] > 0)).any(-1)
    quant = torch.where(eliminate, env.quantifier[:, None], 0).amax(-1)
    return Routes(~external.any(-1), valid, prefix[..., -1] > capacity, reach,
                  leaves, route(0), route(1), mass, quant)


def marginal(values, plan):
    with torch.autocast(values.device.type, enabled=False):
        mean = (plan.mass.float() @ values.float().flatten(-2)).view_as(values).to(values)
    # One representative per equivalence class of live assignments.
    # Avoid expanding node values over an A x A x D temporary.
    present = (plan.mass > 0).any(2)
    index = plan.mass.argmax(-1)[..., None, None].expand_as(values)
    included = present[..., None, None]
    low = torch.ones_like(values).scatter_reduce(
        2, index, torch.where(included, values, 1.), reduce='amin').gather(2, index)
    high = torch.zeros_like(values).scatter_reduce(
        2, index, torch.where(included, values, 0.), reduce='amax').gather(2, index)
    exists = torch.stack((high[..., 0], low[..., 1]), -1)
    forall = torch.stack((low[..., 0], high[..., 1]), -1)
    q = plan.quantifier[..., None, None, None]
    return torch.where(q == 1, exists, torch.where(q == 2, forall, mean))


def understand(f: Formula, target: Address, cache: Cache, bindings: Bindings | None = None,
               capacity: int = 8, temporal: Temporal | None = None) -> Result:
    """Evaluate a requested occurrence. An inactive address is -1.
    Only cache closed targets. A malformed dependency cannot become ready.
    """
    if not 1 <= capacity <= 16:
        raise ValueError('assignment capacity must be in [1,16]')
    b, n = f.valid.shape
    slot = target.node.clamp(0, n-1)
    active = (target.node >= 0) & (target.node < n) & (target.generation == f.generation)
    plan = None if bindings is None else routes(f, bindings, capacity)
    closed = torch.ones_like(f.valid) if plan is None else plan.closed
    valid = f.valid & ((f.children >= -1) & (f.children < n)).all(-1)
    overflow = torch.zeros_like(active)
    if plan is not None:
        overflow = active & (take(plan.reach, slot).bool() & plan.overflow).any(1)
        valid = valid & plan.valid & ~plan.overflow
    active = active & ~overflow & take(closed & valid, slot)
    left, right = f.children.clamp(0, n-1).unbind(-1)
    right = right.clone()
    pair = f.children[..., 1] >= 0
    leaf = (f.children == -1).all(-1)
    current = cache.ready & (cache.generation == f.generation)[:, None] & closed
    ready = valid & (leaf | current)
    values = f.values if plan is None else marginal(plan.leaves, plan)
    if plan is None:
        values = torch.where(current[..., None, None], cache.idea, values)
    else:
        values = torch.where(current[..., None, None, None], cache.idea[:, :, None], values)

    # No identity can be reserved by constructing or inspecting a different
    # subtree. The non-temporal evaluator needs no identity bank.
    if temporal is not None:
        if plan is not None:
            raise ValueError("resolve lexical assignments before temporal publication")
        wanted = temporal.reachable & active[:, None]
        pool = temporal.pool
        slots = temporal.slots
    else:
        slots = torch.full_like(f.valid, -1, dtype=torch.long)
        pool = ()

    def condition(step, ready, values, slots, overflow, pool):
        return (step < n) & (active & ~take(ready, slot)).any()

    def advance(step, ready, values, slots, overflow, pool):
        frontier = valid & ~ready & (f.children[..., 0] >= 0) & ready.gather(1, left)
        frontier = frontier & (~pair | ready.gather(1, right))
        a, b = take(values, left), take(values, right)
        if plan is None:
            fresh = compose(a, b, f.operator, pair, f.negate)
        else:
            a = a.gather(2, plan.left[..., None,None].expand_as(a))
            b = b.gather(2, plan.right[..., None,None].expand_as(b))
            fresh = compose(a, b, f.operator[:, :, None], pair[..., None], f.negate[..., None])
            fresh = marginal(fresh, plan)
        if temporal is not None:
            from IdentityCredit import bind_round
            # Serialize only writers to the same temporal bank. All other
            # independent nodes still advance together.
            frontier = frontier & wanted & ~take(ready, slot)[:, None]
            pending = frontier & temporal.bind & (slots < 0)
            index = pending.long().argmax(1)
            issue = pending.any(1)
            child = take(left, index)
            operand = take(values, child)
            truth = take(temporal.truth, child)
            old = pool[4]
            pool = bind_round(pool, temporal.scorer, issue, operand.amax(-1),
                              take(temporal.where, child), truth, take(temporal.orders, child))
            added = pool[4] & ~old
            created = added.any(1)
            picked = added.long().argmax(1)
            selected = (torch.arange(n, device=slot.device) == index[:, None]) & created[:, None]
            slots = torch.where(selected, picked[:, None], slots)
            weights = take(pool[7], picked)
            excess = created & ((weights > 0).sum(1) > capacity)
            overflow = overflow | excess
            with torch.autocast(values.device.type, enabled=False):
                candidates = pool[1].float()[..., None] * pool[0].float()[:, :, None, :]
                mixture = (weights.float()[..., None, None] * candidates).sum(1)
            fresh = torch.where(selected[..., None, None], mixture[:, None].to(fresh), fresh)
            frontier = frontier & (~temporal.bind | selected) & ~overflow[:, None]
        else:
            slots = slots.clone()
            overflow = overflow.clone()
        # A cycle or unresolved dependency cannot make progress.
        mask = frontier.reshape(*frontier.shape, *([1]*(values.ndim-2)))
        return (torch.where(frontier.any(), step + 1, n), ready | frontier,
                torch.where(mask, fresh, values), slots, overflow, pool)

    step, ready, values, slots, overflow, pool = torch.while_loop(condition, advance,
        (slot.new_zeros(()), ready.contiguous(), values.contiguous(), slots, overflow, pool))
    complete = active & take(ready, slot) & ~overflow
    answer = take(values if plan is None else values[:, :, 0], slot)
    write = complete[:, None] & (torch.arange(n, device=slot.device) == slot[:, None])
    if temporal is not None:
        # An incomplete read cannot leak a partial reservation into a
        # later read. A completed bind is immutable and executes only once.
        pool = tuple(torch.where(complete.reshape(b, *([1]*(x.ndim-1))), x, old)
                     for x, old in zip(pool, temporal.pool))
        slots = torch.where(complete[:, None], slots, temporal.slots)
        bound = (slots >= 0) & ready & complete[:, None]
        base = torch.where(bound[..., None,None], values, cache.idea)
        current = current | bound
    else:
        base, slots, pool = cache.idea, None, None
    idea = torch.where(write[..., None, None], answer[:, None], base)
    return Result(Cache(idea, current | write, f.generation),
                  torch.where(complete[:, None,None], answer, 0.), complete, step, overflow, slots, pool)
