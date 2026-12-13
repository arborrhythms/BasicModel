"""Expectation: the vertical spread on the structure's own matrices.

What is expected is a fan up and a share down over the Pi and the
Sigma of every order, read by the size of their weights. It adds no
parameter, writes only the expected field, and is never evidence.

The structure read, as edges from a row to what it reads (its inputs):

* a concept of order zero reads the percept lanes through its Sigma;
* a basic percept reads its parts (the first Pi's for entries), each at
  its weight;
* each output lane of a symbol reads the lanes its Pi's entries select,
  each at its entry's weight;
* each input lane of a kind's Sigma contributes to the pile selected by
  that lane's coefficient, in proportion to its magnitude.

Up: a node's value is split among the rows that read it, each by its
weight's share of all the weights it is read with (its fan). Down: a row's
value is split among its inputs, each by its weight's share of the row.
What a node receives from several rows is joined as the product on
complements, one less the product of one less each share: it stays below
one and in order, more rows that give, a higher value.
"""
from dataclasses import dataclass
from typing import NamedTuple
from weakref import ref as _weakref
import torch


@dataclass(frozen=True)
class Prediction:
    value: torch.Tensor
    rows: torch.Tensor
    active: torch.Tensor
    target: torch.Tensor | None = None


class LaneEdges(NamedTuple):
    """Addresses in the flattened (node, lane) space and each connection's magnitude."""
    parent: torch.Tensor
    child: torch.Tensor
    weight: torch.Tensor


def _lane_edges(parent, child, parent_lane, child_lane, weight):
    return LaneEdges((2 * parent[:, None] + parent_lane).flatten(),
                     (2 * child[:, None] + child_lane).flatten(), weight.expand(-1, 2).flatten())


def _sigma_edge(parent, child, value, adjustment):
    from Layers import lane_coefficients, weight_signs
    coefficients = lane_coefficients(value, adjustment)
    lanes = torch.arange(2, device=value.device)
    routes = _lane_edges(parent, child, (coefficients < 0).long(), lanes, coefficients.abs())
    return parent, child, value.abs(), weight_signs(value), routes


def _product_edge(parent, child, weight, inputs=None):
    lanes = torch.arange(2, device=weight.device)
    routes = _lane_edges(parent, child, lanes, lanes if inputs is None else inputs, weight[:, None])
    return parent, child, weight, torch.ones_like(weight), routes


def _join_routes(routes):
    return LaneEdges(*(torch.cat(parts) for parts in zip(*routes, strict=True)))


@dataclass(frozen=True)
class Structure:
    """The structure as edges ``parent reads child`` over one node space:
    the concepts at their inventory rows ``[0, V)``, the symbols
    ``[V, V + T)``, the basic percepts ``[V + T, V + T + R)`` and the
    parts of the first Pi ``[V + T + R, N)``. The parent/child columns
    describe membership for structural queries. The lane edges give the
    routes used by the spread. A signed edge alone defines opposite routes
    of equal magnitude."""
    parent: torch.Tensor
    child: torch.Tensor
    weight: torch.Tensor
    swap: torch.Tensor
    concepts: int
    symbols: int
    percepts: int
    parts: int
    part_keys: tuple
    upper_depth: int | None = None
    routes: LaneEdges | None = None
    node_capacity: int | None = None
    has_symbols: bool | None = None
    has_percepts: bool | None = None
    has_parts: bool | None = None

    def lane_edges(self):
        if self.routes is not None:
            return self.routes
        lanes = torch.arange(2, device=self.weight.device)
        targets = torch.where(self.swap[:, None] < 0, 1 - lanes, lanes)
        return _lane_edges(self.parent, self.child, targets, lanes, self.weight[:, None])

    @property
    def size(self):
        return self.concepts + self.symbols + self.percepts + self.parts

    @property
    def percept_start(self):
        return self.concepts + self.symbols

    @property
    def part_start(self):
        return self.concepts + self.symbols + self.percepts


def rule_order(owner, row):
    expected = owner._expected_knowing
    row_i = int(row)
    base = expected._base if expected._base is not None else expected
    ver = getattr(base, '_version', None)
    cache = getattr(owner, '_rule_order_cache', None)
    if (cache is None or cache[0]() is not base or cache[1] != ver
            or cache[2] != expected.shape or cache[3] != expected.storage_offset()):
        rows_sorted = expected.detach().amax(-1).argsort(dim=-1, descending=True, stable=True).tolist()
        table = tuple(tuple(r) for r in rows_sorted)
        cache = (_weakref(base), ver, expected.shape, expected.storage_offset(), table)
        owner._rule_order_cache = cache
    return cache[4][row_i]


def definition_depth(store, size, topology):
    """Upper bound on concept → symbol → member hops, or None for a cycle."""
    cached = store.__dict__.get('_definition_depth')
    if cached is not None and cached[0] is topology[0]:
        return cached[1]
    parents, remaining = {}, {}
    for target, column in zip(store._rows, store._cols, strict=True):
        if 0 <= target < size and column != store.bias_column():
            for source in store.column_rows(column):
                parents.setdefault(source, set()).add(target)
                remaining.setdefault(target, set()).add(source)
    # A node with no definition starts at height zero. Each completed
    # definition adds two hops, including the intervening symbol.
    ready = list(parents.keys() - remaining.keys())
    height = 0
    while ready:
        following = []
        for source in ready:
            for target in parents.get(source, ()):
                remaining[target].remove(source)
                if not remaining[target]:
                    del remaining[target]
                    following.append(target)
        if following:
            height += 2
        ready = following
    result = None if remaining else height
    store.__dict__['_definition_depth'] = topology[0], result
    return result


def _store_edges(owner, V, device):
    """The symbols' Pi and the kinds' Sigma over every inventory row."""
    from Spaces import _concept_alloc_of
    store = (None if getattr(owner, '_concept_allocator', None) is None else
             _concept_alloc_of(owner).layer(0))
    edges = []
    T, height = 0, 0
    if getattr(store, '_thing_columns', False) and store.values is not None and (store.values.numel() if torch.compiler.is_compiling() else store.nnz):
        T, symbol, member, positions, targets, sources, entries = store.spread_indices(V, device)
        if T:
            table = store.symbol_table
            weights = table.weights().to(device)
            # Each member is an entry of the symbol's Pi, carried by its
            # weight: the principal's one, every other its learned weight.
            power = weights.index_select(0, entries)
            edges.append(_product_edge(symbol, member, power, table.pi.member_routes(entries)))
            value = store.values.to(device).index_select(0, positions)
            adjustment = store.contrary_adjustments.to(device).index_select(0, positions)
            edges.append(_sigma_edge(targets, sources, value, adjustment))
            height = definition_depth(store, V, store.inventory_indices(V, device))
    return T, edges, height


def structure(owner, device=None):
    """The edges of the structure as it stands now; the weights carry the
    matrices' gradient."""
    V = int(owner.nVectors)
    sigma = getattr(owner, 'order_zero', None)
    device = owner._expected_knowing.device if device is None else device
    compiling = torch.compiler.is_compiling()
    use_cache = not compiling and not torch.is_grad_enabled()
    if use_cache:
        from Spaces import _concept_alloc_of
        alloc = getattr(owner, '_concept_allocator', None)
        store = None if alloc is None else _concept_alloc_of(owner).layer(0)
        st_vals = None if store is None else getattr(store, 'values', None)
        st_adj = None if store is None else getattr(store, 'contrary_adjustments', None)
        sym_tbl = None if store is None else getattr(store, 'symbol_table', None)
        sym_pi_val = None if sym_tbl is None else getattr(sym_tbl.pi, 'value', None)
        oz_val = None if sigma is None else getattr(sigma, 'value', None)
        oz_tbl = None if sigma is None else getattr(sigma, 'table', None)
        oz_con = None if sigma is None else getattr(sigma, 'contrary', None)
        basic = getattr(owner, 'basic_percepts', None)
        pi = None if basic is None else getattr(basic, 'pi', None)
        pi_raw = None if pi is None else getattr(pi, 'raw_values', None)
        pi_idx = None if pi is None else getattr(pi, 'indices', None)
        pi_msk = None if pi is None else getattr(pi, 'mask', None)
        key = (
            V,
            torch.device(device),
            None if store is None else (
                id(store), bool(getattr(store, '_thing_columns', False)),
                store.nnz, len(store._rows), getattr(store, '_record_revision', 0),
                id(st_vals), None if st_vals is None else getattr(st_vals, '_version', None),
                id(st_adj), None if st_adj is None else getattr(st_adj, '_version', None),
                None if sym_tbl is None else sym_tbl.revision,
                id(sym_pi_val), None if sym_pi_val is None else getattr(sym_pi_val, '_version', None),
            ),
            None if sigma is None else (
                id(sigma), sigma.nInput, sigma.nnz, getattr(sigma, '_topology', None),
                id(oz_val), None if oz_val is None else getattr(oz_val, '_version', None),
                id(oz_tbl), None if oz_tbl is None else getattr(oz_tbl, '_version', None),
                id(oz_con), None if oz_con is None else getattr(oz_con, '_version', None),
            ),
            None if pi is None else (
                id(pi), pi.n_rows, pi.nnz, len(pi.keys), pi.active_out,
                id(pi_raw), None if pi_raw is None else getattr(pi_raw, '_version', None),
                id(pi_idx), None if pi_idx is None else getattr(pi_idx, '_version', None),
                id(pi_msk), None if pi_msk is None else getattr(pi_msk, '_version', None),
            ),
        )
        cached = owner.__dict__.get('_structure_cache')
        if cached is not None and cached[0] == key:
            return cached[2]
    T, edges, height = _store_edges(owner, V, device)
    R, P, keys = 0, 0, ()
    if sigma is not None and (sigma.value.numel() if compiling else sigma.nnz):
        R = int(sigma.nInput)
        basic = getattr(owner, 'basic_percepts', None)
        # The entries the way up reads.
        rows, inputs, value = (t.to(device) for t in sigma.entries_read())
        # A place of the table with no input carries nothing.
        live = (rows >= 0) & (rows < V) & (inputs >= 0) & (inputs < R)
        value = torch.where(live, value, 0.)
        rows = rows.clamp(0, max(0, V - 1))
        inputs = inputs.clamp(0, max(0, R - 1))
        adjustment = (torch.where(live, sigma.contrary_adjustment().to(value), 0.)
                      if hasattr(sigma, 'contrary_adjustment') else torch.zeros_like(value))
        edges.append(_sigma_edge(rows, V + T + inputs, value, adjustment))
        pi = getattr(basic, 'pi', None)
        if pi is not None and pi.n_rows:
            keys = tuple(pi.keys)
            P = len(keys)
            row_of, col, weight = pi.entries(device=device)
            keep = col >= 0
            # Against and standing-bias seats carry no forward part edge.
            # Give muted seats an in-range source even with an empty catalog;
            # their value and their pullback are both exactly zero.
            source = torch.where(keep, V + T + R + col, 0)
            edges.append(_product_edge(V + T + row_of, source, torch.where(keep, weight, 0.)))
    if edges:
        parents, children, weights, signs, routes = zip(*edges, strict=True)
        parent, child, weight, swap = map(torch.cat, (parents, children, weights, signs))
        routes = _join_routes(routes)
        swap = swap.to(weight)
    else:
        parent = child = torch.zeros(0, dtype=torch.long, device=device)
        weight = torch.zeros(0, device=device)
        swap = torch.zeros(0, device=device)
        routes = LaneEdges(parent, child, weight)
    built = Structure(parent, child, weight, swap, V, T, R, P, keys, height, routes)
    if use_cache:
        refs = (st_vals, st_adj, sym_pi_val, oz_val, oz_tbl, oz_con, pi_raw, pi_idx, pi_msk)
        owner.__dict__['_structure_cache'] = (key, refs, built)
    return built


def union(*values):
    """One less the product of one less each value."""
    rest = 1. - values[0]
    for value in values[1:]:
        rest = rest * (1. - value)
    return 1. - rest


def _carry_lanes(values, source, target, share, start=0, end=None):
    """Fan each scalar lane onto its wired destinations and join incoming
    shares, at the nodes from ``start`` to ``end`` alone (every node where
    not given): an edge into a node outside them is joined at one lane past
    them, which is not returned."""
    flat = values.transpose(1, 2).flatten(0, 1)
    first, last = 2 * start, flat.shape[0] if end is None else 2 * end
    rows = last - first + 1
    cols = flat.shape[1]
    rest = flat.new_ones(rows, cols)
    if not torch.compiler.is_compiling() and source.numel() * cols > (1 << 22):
        chunk = max(1, (1 << 22) // max(1, cols))
        for s_i, t_i, w_i in zip(source.split(chunk), target.split(chunk), share.split(chunk)):
            carried = flat.index_select(0, s_i) * w_i[:, None]
            at = torch.where((t_i >= first) & (t_i < last), t_i - first, last - first)
            if rest.requires_grad or carried.requires_grad:
                rest = rest.scatter_reduce(0, at[:, None].expand_as(carried), 1. - carried, 'prod')
            else:
                rest.scatter_reduce_(0, at[:, None].expand_as(carried), 1. - carried, 'prod')
    else:
        carried = flat.index_select(0, source) * share[:, None]
        at = torch.where((target >= first) & (target < last), target - first, last - first)
        rest = rest.scatter_reduce(0, at[:, None].expand_as(carried), 1. - carried, 'prod')
    return (1. - rest[:-1]).unflatten(0, (-1, 2)).transpose(1, 2)


def _carry(values, source, target, share, swap, size):
    """Each edge carries its source's two lanes, by its share, to its
    target, through its sign ``swap`` (:meth:`Layers.NotLayer.exchange`);
    joined at each target as the product on complements."""
    from Layers import NotLayer
    lanes = NotLayer.exchange(values.index_select(0, source), swap)
    lanes = lanes * share[:, None, None]
    index = target.reshape(-1, *([1] * (lanes.ndim - 1))).expand_as(lanes)
    rest = values.new_ones(size, *values.shape[1:]).scatter_reduce(0, index, 1. - lanes, 'prod')
    return 1. - rest


def _flow(graph, observed, percepts, depth, *, native=False, rise=None, mask=None):
    """The sources, and the spread's up and down at every node, detached.

    ``rise(source, up)``, where given, is what a node carries up and down in
    place of the two joined (a look's cycle weighs it against what was
    expected, :func:`LookNetwork.prime`); ``mask`` ``[N, B, 1]`` in [0, 1],
    where given, multiplies what each node receives on the way down
    (``look``'s prediction)."""
    N = graph.size if graph.node_capacity is None else graph.node_capacity
    source = observed.new_zeros(N, *observed.shape[1:])
    source[:min(len(observed), graph.concepts)] = observed[:graph.concepts]
    if percepts is not None and graph.parts:
        source[graph.part_start:graph.part_start + len(percepts)] = percepts[:graph.parts]
    source = source.detach().clamp(0., 1.)
    up, down = torch.zeros_like(source), torch.zeros_like(source)
    if not len(graph.parent):
        return source, up, down, None, None
    share_cached = None
    if not torch.compiler.is_compiling():
        share_cached = getattr(graph, '_flow_share_cache', None)
        share_key = (N, observed.dtype, observed.device, id(graph.weight), getattr(graph.weight, '_version', None))
        if share_cached is not None and share_cached[0] == share_key:
            parent, child, up_share, down_share, fan, row = share_cached[2]
        else:
            share_cached = None
    if share_cached is None:
        parent, child, weights = graph.lane_edges()
        weight = weights.detach().to(observed)
        tiny = torch.finfo(weight.dtype).tiny
        fan = weight.new_zeros(2 * N).index_add(0, child, weight).clamp_min(tiny)
        row = weight.new_zeros(2 * N).index_add(0, parent, weight).clamp_min(tiny)
        up_share = weight / fan.index_select(0, child)
        down_share = weight / row.index_select(0, parent)
        if not torch.compiler.is_compiling():
            object.__setattr__(
                graph, '_flow_share_cache',
                (share_key, graph.weight, (parent, child, up_share, down_share, fan, row)),
            )
    # After the longest path, each node already sees its final inputs.
    # Concept-only sources need no upward passes through parts or percepts.
    # An unbounded or externally supplied graph retains the full depth.
    has_symbols = bool(graph.symbols) if graph.has_symbols is None else graph.has_symbols
    has_percepts = min(graph.percepts, 1) if graph.has_percepts is None else int(graph.has_percepts)
    has_parts = min(graph.parts, 1) if graph.has_parts is None else int(graph.has_parts)
    upper = 0 if native and not has_symbols else graph.upper_depth
    down_rounds = up_rounds = depth
    if upper is not None:
        # min(count, 1), not int(bool(count)): a count Dynamo has made
        # symbolic stays an integer (a SymBool cannot enter torch.while_loop).
        down_rounds = min(depth, upper + has_percepts + has_parts)
        up_rounds = down_rounds if percepts is not None else min(depth, upper)
    for _ in range(up_rounds):
        risen = union(source, up) if rise is None else rise(source, up)
        up = _carry_lanes(risen, child, parent, up_share)
    for _ in range(down_rounds):
        held = union(source, up, down) if rise is None else union(rise(source, up), down)
        down = _carry_lanes(held, parent, child, down_share)
        if mask is not None:
            down = down * mask
    return source, up, down, fan, row


def spread(owner, observed, *, percepts=None, structure_=None, native=None):
    """The expected value of every node, ``[N, B, 2]``, from the observed
    concepts ``observed`` ``[V, B, 2]`` (and, where given, the present
    parts of the first Pi ``percepts`` ``[P, B, 2]``): up once by the fan,
    then down once by the share, each joined as the product on complements.
    The observed values are the
    sources and are not returned as expected. It is arithmetic: nothing is
    taught through it."""
    graph = structure(owner, observed.device) if structure_ is None else structure_
    depth = 4 * (len(owner._order_caps()) + 1)
    is_native = (structure_ is None) if native is None else bool(native)
    with torch.no_grad():
        _, up, down, _, _ = _flow(graph, observed, percepts, depth, native=is_native)
    return union(up, down), graph


def prepare_prime(owner, device):
    """Prepare the present-evidence graph outside the compiled opening."""
    from dataclasses import replace
    graph = structure(owner, device)
    capacity = max(512, 1 << (max(1, graph.size) - 1).bit_length())
    return replace(graph, symbols=0, percepts=0, parts=0, part_keys=(),
                   node_capacity=capacity, has_symbols=bool(graph.symbols),
                   has_percepts=bool(graph.percepts), has_parts=bool(graph.parts))


def prime(owner, concepts, *, prepared=None):
    """Spread the two present evidence lanes independently at each reading."""
    V, B, E = concepts.shape[:3]
    observed = concepts.detach().clamp(0., 1.).reshape(V, B * E, 2)
    value, _ = spread(owner, observed, structure_=prepared, native=True)
    reached = value[:V].reshape(V, B, E, 2).to(concepts)
    return concepts + reached * (1. - concepts)


def _staged(owner, observed, percepts, stage, count=None):
    graph = structure(owner, observed.device)
    depth = 4 * (len(owner._order_caps()) + 1)
    flow = _flow(graph, observed, percepts, depth, native=True)
    return _read_stage(graph, flow, stage, count)


def _read_stage(graph, flow, stage, count=None):
    """A stage's nodes as the spread leaves them, with the gradient of the
    stage's own edges alone; ``count``: its first ``count`` nodes alone."""
    source, up, down, fan, _ = flow
    lo, hi = ((0, graph.concepts) if stage == 'concepts' else (graph.percept_start, graph.part_start))
    if count is not None:
        hi = min(hi, lo + count)
    if fan is None:
        return union(up, down)[lo:hi]
    # Each parent reduces its incoming edges independently, so carrying onto
    # the destination stage's nodes alone keeps exactly its local pullback
    # with fixed-size edges.
    parent, child, weights = graph.lane_edges()
    share = weights.to(source) / fan.index_select(0, child)
    reading = _carry_lanes(union(source, up), child, parent, share, lo, hi)
    return union(reading, down[lo:hi])


def staged(owner, observed, *, percepts=None):
    """The expected concepts ``[V, B, 2]`` with the gradient of their own
    stage alone: each concept's reading of the things beneath it (its
    Sigma's entries, by their share of the fan), from what the spread left
    beneath, detached; what reaches it from above is detached too. No
    gradient crosses into another stage or the way back."""
    return _staged(owner, observed, percepts, 'concepts')


def staged_percepts(owner, observed, *, percepts=None, count=None):
    """The expected basic percepts ``[R, B, 2]`` with the gradient of their
    own stage alone: each basic percept's reading of its parts (the first
    Pi's for entries, by their share of the fan), from what the spread left
    at the parts, detached; what reaches it from the concepts above is
    detached. ``count``: the first ``count`` basic percepts alone."""
    return _staged(owner, observed, percepts, 'percepts', count)


def stage_values(owner, observed, *, percepts=None, structure_=None):
    """What arrives at each stage from the observed concepts: the concepts
    themselves, and each symbol's two lanes, the product of its members'
    (the symbols' Pi). ``dict(concepts=[V, B, 2], symbols=[T, B, 2])``."""
    graph = structure(owner, observed.device) if structure_ is None else structure_
    V, T = graph.concepts, graph.symbols
    concepts = observed[:V].detach()
    symbols = concepts.new_zeros(T, *concepts.shape[1:])
    if T and V:
        parent, child, powers = graph.lane_edges()
        held = (parent >= 2 * V) & (parent < 2 * (V + T))
        children = torch.where(held, child, 0)
        parents = torch.where(held, parent - 2 * V, 2 * T)
        operands = concepts.transpose(1, 2).flatten(0, 1).index_select(0, children)
        factors = torch.where(held[:, None], operands, 1.).pow(powers[:, None])
        products = concepts.new_zeros(2 * T + 1, concepts.shape[1]).scatter_reduce(
            0, parents[:, None].expand_as(factors), factors, 'prod', include_self=False)
        symbols = products[:-1].unflatten(0, (T, 2)).transpose(1, 2)
    return dict(concepts=concepts, symbols=symbols)


def expected(owner, knowing, *, percepts=None, publish=True):
    """The expected concepts ``[B, W, 2]`` of the observed ``knowing``
    ``[B, W, 2]`` (``W`` the inventory or its first order), detached; the
    opening (``publish``) also records the expected basic percepts and parts
    (``_expected_percepts``, ``_expected_parts``) and the expected symbols
    (``_expected_symbols``)."""
    B, width = knowing.shape[:2]
    V = int(owner.nVectors)
    observed = knowing.new_zeros(V, B, 2)
    observed[:width] = knowing.transpose(0, 1).detach()
    value, graph = spread(owner, observed, percepts=percepts)
    from LookForecast import ForecastTrial
    if publish and not ForecastTrial.is_active(owner):
        owner._expected_percepts = value[graph.percept_start:graph.part_start]
        owner._expected_parts = (graph.part_keys, value[graph.part_start:])
        owner._expected_symbols = value[graph.concepts:graph.percept_start]
    return value[:V].transpose(0, 1)


def percept_cost(owner, before, arrived, *, stages=None):
    """The basic percepts' stage at one look, ``[B]``: what each basic
    percept expected from what the earlier looks left (``before`` ``[B, V,
    2]``), with the gradient of its own entries of the first Pi alone,
    against the basic percepts the look brought (``arrived`` ``[B, R, 2]``
    for the first ``R`` basic percepts)."""
    V = int(owner.nVectors)
    B = before.shape[0]
    observed = before.new_zeros(V, B, 2)
    observed[:before.shape[1]] = before.transpose(0, 1).detach()
    expected = staged_percepts(owner, observed, count=arrived.shape[1])
    R = min(arrived.shape[1], len(expected))
    if not R:
        return before.new_zeros(B)
    error = (expected[:R] - arrived[:, :R].transpose(0, 1).detach()).square().mean((0, 2))
    if stages is None:
        owner._expectation_stages = dict(getattr(owner, '_expectation_stages', None) or {},
                                         percepts=error.detach().mean())
    else:
        stages['percepts'] = error.detach().mean()
    return error


def look_cost(owner, before, arrived, *, stages=None):
    """The stages of expectation at one look. ``before`` ``[B, V, 2]`` is
    what the earlier looks left, ``arrived`` ``[B, V, 2]`` what the look
    brought. The concepts' stage: what each concept expected, with the
    gradient of its own entries alone, against what arrived, ``[B]``. The
    symbols' stage measures the forecast against the symbol Pi products
    of the arriving concepts (``_expectation_stages``)."""
    V = int(owner.nVectors)
    B = before.shape[0]
    observed = before.new_zeros(V, B, 2)
    observed[:before.shape[1]] = before.transpose(0, 1).detach()
    target = arrived.new_zeros(V, B, 2)
    target[:arrived.shape[1]] = arrived.transpose(0, 1).detach()
    # Both errors read this candidate's topology at the same instant.
    # Only the local stage reattaches its own weights to the detached flow.
    graph = structure(owner, observed.device)
    flow = _flow(graph, observed, None, 4 * (len(owner._order_caps()) + 1), native=True)
    concepts = _read_stage(graph, flow, 'concepts')
    error = (concepts - target).square().mean((0, 2))
    with torch.no_grad():
        symbols = stage_values(owner, target, structure_=graph)['symbols']
        rows = slice(graph.concepts, graph.percept_start)
        expected_symbols = union(flow[1][rows], flow[2][rows])
        scores = dict(concepts=error.detach().mean(),
                      symbols=(expected_symbols - symbols).square().mean() if len(symbols) else error.new_zeros(()))
        if stages is None:
            owner._expectation_stages = {**(getattr(owner, '_expectation_stages', None) or {}), **scores}
        else:
            stages.update(scores)
    return error


def open_prediction(model, present, *, sid=None):
    """What is expected at the sentence's open, from what it has observed so
    far, written to ``_expected_knowing`` for its readers; each look writes
    it anew (:class:`LookForecast.LookForecast`)."""
    owner = model._concept_owner()
    owner._serial_concept_path = bool(getattr(getattr(model, 'inputSpace', None), '_serial_word_major', False)
                                      or getattr(model, 'word_brackets', False) and getattr(model, 'serial_object_meta', False))
    owner._concept_prediction_open = True
    B = len(present)
    if B > owner.nStreams:
        raise RuntimeError('concept prediction exceeds constructed streams')
    rows = torch.arange(owner._order_caps()[0], device=present.device)
    knowing = owner._observed_knowing[:B].detach().clone()
    from IdeaRead import open_read
    open_read(model, knowing)
    prediction = expected(owner, knowing)
    model._concept_prediction = Prediction(prediction[:, :len(rows)], rows, present.clone())
    with torch.no_grad():
        stored = owner._expected_knowing[:B]
        stored.copy_(torch.where(present[:, None, None], prediction, stored))


def write_look(owner, rows, value, *, active=None):
    """Write what is expected at a look, ``value`` ``[B, W, 2]`` at inventory
    rows ``rows`` ``[W]``. Each active stream replaces its forecast."""
    with torch.no_grad():
        B = value.shape[0]
        stored = owner._expected_knowing[:B]
        if active is None:
            stored.zero_()
            stored[:, rows] = value.detach()
        else:
            updated = torch.zeros_like(stored).index_copy(1, rows, value.detach())
            stored.copy_(torch.where(active.reshape(-1, 1, 1), updated, stored))


def loss(model):
    """The per-stream total of the concept forecast errors held by STM."""
    costs = model.conceptualSpace.stm.model_state.look_costs
    return None if costs is None else costs[0][0]


def complete(model, present, registry):
    """Charge the kept path's two forecast totals to their respective stages."""
    stm = model.conceptualSpace.stm.model_state
    open_cost = getattr(stm, 'opening_concept_cost', None)
    if hasattr(stm, 'opening_concept_cost'):
        stm.opening_concept_cost = None
    if stm.look_costs is not None:
        totals, active = stm.look_costs
        if open_cost is not None:
            totals = (totals[0] + open_cost[0], *totals[1:])
            active = active | open_cost[1]
        for name, total in zip(('expectation.concepts', 'expectation.percepts'), totals):
            registry.error(name, total, 1., mask=active & present, category='expectation')
    elif open_cost is not None:
        registry.error('expectation.concepts', open_cost[0], 1., mask=open_cost[1] & present,
                       category='expectation')
    stm.look_costs = None


class LadderSpread(NamedTuple):
    """Directed projection from pass-through columns to their readers' bases."""
    source: torch.Tensor
    target: torch.Tensor
    unit: torch.Tensor
    share: torch.Tensor


@torch.no_grad()
def prepare_ladders(owner, like):
    """Read the present order-zero implications once, before the look loop.

    When a row states an implication on a peer, the reader is raised a
    rung. The two order-zero coordinates have different units: measure
    each as the response of its Sigma to unit presence. Divide the fan
    of each antecedent by the magnitudes of its stated entries. As for
    vertical spread, preparation reads the sparse topology outside the
    compiled round. No temporal or inferred columns are added.
    """
    store = owner._concept_allocator.layer(0)
    ladders = store.ladders()
    if not ladders:
        return None
    width = owner._order_caps()[0]
    index = store._index
    edges = []
    for target, rungs in ladders.items():
        if target >= width or 1 not in rungs:
            continue
        reader = rungs[1]
        for column in store.stated_columns(reader):
            source = store.pass_through_row(column)
            pos = index.get((reader, column))
            if source is not None and source < width and source != target and pos is not None:
                edges.append((source, target, pos))
    if not edges:
        return None
    source, target, positions = torch.tensor(edges, device=like.device).T
    weights = store.values.index_select(0, positions).float().abs()
    fan = weights.new_zeros(width).index_add(0, source, weights)
    share = weights / fan.index_select(0, source).clamp_min(torch.finfo(weights.dtype).tiny)
    rows = range(len(owner.basic_percepts.index))
    ones = like.new_ones((len(rows), 1, 1))
    values = torch.stack((ones, torch.zeros_like(ones)), -1)
    unit = owner.order_zero_field(values, rows, range(width))[:, 0, 0].float()
    return LadderSpread(source, target, unit, share)


def through_ladders(current, graph):
    """Prime the current symbols, keeping the actual observation and delay intact."""
    if graph is None:
        return current
    source, target, unit, share = graph
    with torch.no_grad():
        # Project onto the source's response to unit presence. A silent
        # source cannot contribute. Combine incoming shares on complements
        # before converting back to the destination's two lanes.
        seen = current.index_select(1, source).float()
        scale = unit.index_select(0, source)
        presence = (seen * scale).sum(-1) / scale.square().sum(-1).clamp_min(torch.finfo(scale.dtype).tiny)
        weight = presence.clamp(0., 1.) * share
        rest = weight.new_ones(len(current), len(unit)).scatter_reduce(
            1, target.expand_as(weight), 1. - weight, 'prod')
        # A fully present destination may be far smaller than one in
        # its Sigma's units. Join evidence on the normalized scale before
        # converting just the additional support to those units.
        lower = current[:, :len(unit)]
        mass = unit.square().sum(-1).clamp_min(torch.finfo(unit.dtype).tiny)
        held = ((lower.float() * unit).sum(-1) / mass).clamp(0., 1.)
        expected = ((1. - rest) * (1. - held))[..., None] * unit
    return torch.cat((lower + expected.to(lower), current[:, len(unit):]), dim=1)
