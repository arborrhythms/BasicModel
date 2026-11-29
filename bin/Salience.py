"""The salience map: a request over symbols carried down onto every
occurrence of a sentence's percept bank by the ways back of the layers of
the way up (rule 79, §19.121).

The way up is the first Pi (a basic percept's row read from the ``.what`` of
an occurrence, or, a place's row, from its ``.where`` and ``.when``), the
Not and the Sigma of order zero, and above it the symbols' Pi and the kinds'
Sigma (:func:`ConceptSpread.structure`). The way down:

* the request is over symbols (symbol ``r`` is concept row ``r``'s) and goes
  down by the symbols' Pi on the entries it has (:func:`_through_symbols`):
  a member's share of a symbol's ask is the ask times the member's weight
  times the product of the other members' values, each raised to its
  weight, at the field given;
* above order zero a concept's ask reaches the order-zero concepts by the
  transposes of the structure above them (:func:`_down`): a Sigma passed by
  its weights, a Not entry passing the share to the other lane, a symbol by
  its weight times the product of its other members' values;
* the order-zero Sigma is passed by its way back
  (:meth:`Layers.SparseSigmaLDU.back_rows`, the one a reconstruction takes,
  its full entries among it where it has them), each lane of the concepts'
  request on its own:
  what each row of the first Pi is asked, a lane's result below nothing
  asking the row's other lane;
* the first Pi's way back: a row's salience at an occurrence is what it is
  asked for times its read of that occurrence, taken back through the
  reading (the greatest of its occurrences): a what's row reads the
  ``.what`` (:func:`BasicPercepts.held_at`), a place's row its share on the
  where wires (:meth:`BasicPercepts.BasicPercepts.where_share`), a where row
  under ``basicFullMatrices`` its places' shares by its weights over the
  where field (:meth:`BasicPercepts.BasicPercepts.where_back`).

What lands on an occurrence is the sum over the rows, never below zero:
nothing is multiplied across modalities. Nothing here is a parameter of its
own, and nothing is read on the host.

The request carries one more term, read from the field as it stands: each
symbol's both, the lesser of its two lanes after the symbols' Pi over the
whole field (:func:`both_of`), asked for. A broad map lights a symbol on
both lanes; a map narrowed to one thing lights one.
"""
from dataclasses import dataclass, replace

import torch


@dataclass(frozen=True)
class SalienceMap:
    events: torch.Tensor      # [B, occurrences] each occurrence's salience
    rows: torch.Tensor        # [R, B, 2] what each basic percept's row is asked


def _product_of_others(parent, value, held, width):
    """For each edge, the product of ``value`` ``[E, ...]`` over the other
    held edges of its ``parent`` ``[E]`` (``held`` ``[E]``), one where it has
    none; a parent has at most ``width`` edges. Each edge's siblings are
    found in the edges sorted by parent, and their values multiplied."""
    E = len(parent)
    if not E:
        return torch.ones_like(value)
    big = torch.iinfo(parent.dtype).max
    key = torch.where(held, parent, big)
    order = key.argsort(stable=True)
    ordered = key.index_select(0, order)
    start = torch.searchsorted(ordered, ordered)
    end = torch.searchsorted(ordered, ordered, right=True)
    at = start[:, None] + torch.arange(width, device=parent.device)[None]               # [E, width]
    sibling = (at < end[:, None]) & (at != torch.arange(E, device=parent.device)[:, None])
    sibling = sibling & (ordered < big)[:, None]
    sorted_value = value.index_select(0, order)
    gathered = sorted_value.index_select(0, at.clamp_max(E - 1).flatten()).reshape(E, width, *value.shape[1:])
    mask = sibling.reshape(E, width, *([1] * (value.ndim - 1)))
    product = torch.where(mask, gathered, 1.).prod(1)
    return torch.ones_like(value).index_copy(0, order, product)


def _down(graph, request, values, depth=8, nodes=None):
    """The gradient of the asked concepts at every node of the structure
    above the basic percepts' members, ``[N, B, readings, 2]``. ``request``
    ``[V, B, readings, 2]``; ``values`` ``[N, B, readings, 2]`` the field's
    values at the nodes, read at a symbol's members (a symbol passes each
    member its weight times the product of its other members' values).
    ``depth`` steps down, enough for the structure's orders; there is no
    test on the host for an earlier end. ``nodes`` (sorted) are the
    structure's nodes that the node axis holds, all of them where not given;
    a node on no edge passes nothing down."""
    from Symbols import SymbolTable
    B, readings = request.shape[1], request.shape[2]
    keep = graph.child < graph.part_start
    parent, child = torch.where(keep, graph.parent, 0), torch.where(keep, graph.child, 0)
    weight = torch.where(keep, graph.weight, 0.).detach().to(request)
    negated = graph.negated & keep
    symbol = (parent >= graph.concepts) & (parent < graph.percept_start) & keep
    # Never below zero; at exactly zero the derivative passes, so that a
    # request that starts at nothing can be taught (as signed_lanes).
    asked = torch.where(request >= 0, request, 0.)
    if nodes is None:
        N = graph.size
        grad = request.new_zeros(N, B, readings, 2)
        grad[:graph.concepts] = asked[:graph.concepts]
    else:
        N = len(nodes)
        concept = (nodes < graph.concepts)[:, None, None, None]
        grad = torch.where(concept, asked.index_select(0, nodes.clamp_max(graph.concepts - 1)), 0.)
        parent, child = torch.searchsorted(nodes, parent), torch.searchsorted(nodes, child)
    # Each edge's factor is the same at every step: its weight and, at a Pi,
    # the product of the other members' values. It reads no request, so it
    # is made once.
    with torch.no_grad():
        # Each member's value raised to its weight, as the way up reads it: an
        # entry at weight zero is a factor of one.
        w = weight[:, None, None, None]
        x = values.index_select(0, child).to(request).clamp_min(0.)
        powered = torch.where(w == 0, 1., x.pow(w))
        others = _product_of_others(parent, powered, symbol, SymbolTable.ENTRIES_PER_ROW)
        factor = torch.where(symbol[:, None, None, None], others, 1.) * weight[:, None, None, None]
    return _Walk.apply(grad, factor, parent, child, negated, depth)


def _step(grad, factor, parent, child, negated, source):
    """``source`` plus each edge's parent share, carried to its child."""
    lanes = grad.index_select(0, parent)
    lanes = torch.where(negated[:, None, None, None], lanes.flip(-1), lanes)
    return source.index_add(0, child, lanes * factor)


class _Walk(torch.autograd.Function):
    """The way down, ``depth`` steps of :func:`_step` from ``source``. It is
    linear in ``source``, so its backward is the same walk on the transposed
    edges, and the walk keeps for the backward only the edges' factor (no
    step keeps a share of its own)."""

    @staticmethod
    def forward(ctx, source, factor, parent, child, negated, depth):
        ctx.save_for_backward(factor, parent, child, negated)
        ctx.depth = depth
        grad = source
        for _ in range(depth):
            grad = _step(grad, factor, parent, child, negated, source)
        return grad

    @staticmethod
    def backward(ctx, out):
        factor, parent, child, negated = ctx.saved_tensors
        # The transpose of an edge: the child's share, by the factor, flipped
        # where the edge is a Not entry, onto the parent.
        back = lambda h: out.index_add(0, parent, torch.where(
            negated[:, None, None, None], (h.index_select(0, child) * factor).flip(-1),
            h.index_select(0, child) * factor))
        h = out
        for _ in range(ctx.depth):
            h = back(h)
        return h, None, None, None, None, None


def _through_symbols(owner, request, values):
    """Each concept's ask from the request over symbols ``request`` ``[V, B,
    2]`` (symbol ``r`` is row ``r``'s), ``[V, B, readings, 2]``, by the
    symbols' Pi on the entries it has: entry ``e`` of symbol ``s`` on
    member ``m`` passes ``request[s] * w_e * prod_{e' != e} x[m']^w_e'``,
    ``x`` the field's ``values`` ``[V, B, readings, 2]`` (one where not
    given). A request with no symbol table, or a table with no entry, is
    each concept's own."""
    from Symbols import SymbolTable
    V, B = request.shape[:2]
    readings = 1 if values is None else values.shape[2]
    asked = torch.where(request >= 0, request, 0.)
    own = asked[:, :, None].expand(-1, -1, readings, -1)
    alloc = getattr(owner, '_concept_allocator', None)
    if alloc is None:
        return own
    table = alloc.symbol_table()
    pi = table.pi
    n = pi.nnz
    if not n:
        return own
    device = request.device
    rows, inputs = pi.entry_row[:n].to(device), pi.entry_input[:n].to(device)
    held = (rows >= 0) & (rows < V) & (inputs >= 0) & (inputs < V)
    rows, inputs = torch.where(held, rows, 0), torch.where(held, inputs, 0)
    weight = table.weights()[:n].detach().to(device=device, dtype=request.dtype)
    weight = torch.where(held, weight, 0.)
    w = weight[:, None, None, None]
    if values is None:
        powered = request.new_ones(n, B, readings, 2)
    else:
        x = values.detach().to(request).index_select(0, inputs).clamp_min(0.)
        powered = torch.where(w == 0, 1., x.pow(w))
    others = _product_of_others(rows, powered, held, SymbolTable.ENTRIES_PER_ROW)
    share = asked.index_select(0, rows)[:, :, None] * w * others
    return request.new_zeros(V, B, readings, 2).index_add(0, inputs, share)


def concepts_asked(owner, request, field=None):
    from CandidateGrowth import read_streams
    return read_streams(owner, lambda: _concepts_asked(owner, request, field), axis=1)


def _concepts_asked(owner, request, field=None):
    """Each concept's request with what reaches it from above order zero,
    ``[V, B, 2]``: the request over symbols taken down their Pi
    (:func:`_through_symbols`), then :func:`_down` on the structure without
    the order-zero Sigma's and the first Pi's edges. ``field`` ``[V, B,
    readings, 2]``, the field's values, gives a Pi's members their values,
    each concept's ask read at the reading where it is greatest; where it
    is not given a Pi passes each member its weight."""
    import ConceptSpread
    device = request.device
    V = owner.nVectors
    values = None
    if field is not None:
        width = min(len(field), V)
        values = request.new_zeros(V, request.shape[1], field.shape[2], 2)
        values[:width] = field[:width].detach().to(values)
    asked = _through_symbols(owner, request[:V], values)
    graph = ConceptSpread.structure(owner, device)
    above = (graph.child < graph.percept_start) & (graph.parent < graph.percept_start)
    graph = replace(graph, parent=torch.where(above, graph.parent, 0),
                    child=torch.where(above, graph.child, 0),
                    weight=torch.where(above, graph.weight, 0.), negated=graph.negated & above)
    if not len(graph.parent):
        return asked.amax(2)
    # Every concept already had a seat in the compact graph. Symbols have
    # construction-time seats too; use those addresses directly, without a
    # value-dependent unique() result or a remapping after each look.
    nodes = torch.arange(graph.percept_start, device=device)
    node_values = asked.new_ones(len(nodes), *asked.shape[1:])
    if values is not None:
        width = min(V, graph.concepts)
        node_values = torch.where((nodes < width)[:, None, None, None],
                                  values.index_select(0, nodes.clamp_max(width - 1)), node_values)
    grad = _down(graph, asked, node_values, 2 * (len(owner._order_caps()) + 1), nodes=nodes)
    return grad[:V].amax(2)


def rows_asked(sigma, rows, concepts):
    """What each of ``rows`` (basic percepts) is asked, ``[R, B, 2]``, by the
    order-zero Sigma's way back of each lane of the concepts' request
    ``concepts`` ``[V, B, 2]``: a lane's result below nothing asks the row's
    other lane (the Not's). A row no concept reads is asked nothing. The
    way back is the Sigma's own (:meth:`Layers.SparseSigmaLDU.back_rows`),
    its full entries among it where it holds them."""
    R, B = len(rows), concepts.shape[1]
    if not R:
        return concepts.new_zeros(R, B, 2)
    n = min(len(concepts), sigma.nOutput)
    every = concepts.new_zeros(sigma.nOutput, B, 2)
    every[:n] = concepts[:n]
    asked = sigma.back_rows(every, rows)
    from Layers import signed_lanes
    f, a = signed_lanes(asked[..., 0]), signed_lanes(asked[..., 1])
    return torch.stack((f[..., 0] + a[..., 1], f[..., 1] + a[..., 0]), -1)


def rows_read(basic, bank):
    """Each row's read of every occurrence of the bank, ``[R, B,
    occurrences]``, for alone: a what's row, the percept it keeps matched
    against the occurrence's ``.what`` by shared size (``held_at``); a
    place's row, its share on the where wires (``where_share``, the first
    Pi's way back to them). Under ``basicFullMatrices`` a where row goes
    back by its weights over the where field (``where_back``); otherwise a
    conjunction, read through its members' rows, reads nothing here."""
    from BasicPercepts import held_at
    if not bank.rows:
        return bank.table.new_zeros(0, *bank.token.shape)
    if bank.read_basis is None:
        part, whole = held_at(bank, bank.table)
        at = basic.place_factor(bank.table, bank.rows)
    else:
        part, whole, _, at = bank.read_basis
    places = getattr(basic, 'place_rows', ())
    through = not getattr(basic, 'full', False)
    keep = torch.tensor([not (through and row in basic.conjunctions) for row in bank.rows], device=at.device)
    read = part * whole * at
    place = [n for n, row in enumerate(bank.rows) if row in places]
    if place:
        share = basic.where_share(bank.table, [bank.rows[n] for n in place]).to(read)
        read = read.index_copy(0, torch.tensor(place, device=read.device), share)
    if not through:
        read = basic.where_back(read, bank.rows)
    return read * keep[:, None, None].to(read)


def through_the_reading(read, token):
    """A row's read of each occurrence ``[R, B, occurrences]`` taken back
    through the way up's reading: a reading's value is the greatest of its
    occurrences' (the way up's), and it goes back to the occurrences that
    hold it. An occurrence of no reading is its own."""
    R, B, O = read.shape
    slot = torch.where(token >= 0, token, O)[None].expand(R, B, O)
    detached = read.detach()
    greatest = detached.new_zeros(R, B, O + 1).scatter_reduce(2, slot, detached, 'amax')
    at = greatest.gather(2, slot)                                             # [R, B, O]
    held = ((detached >= at) & (detached > 0)).to(read)
    own = (token < 0)[None]
    return torch.where(own, read, at * held)


def both_of(owner, field, V):
    """Each symbol's both ``[V, B]`` from the field ``[S, B, readings, 2]``
    as it stands: each concept's two lanes the greatest over the readings
    (:func:`ConceptEvidence.symbols`), each symbol's two lanes after the
    symbols' Pi (the product of its members' lanes, each raised to its
    weight; symbol ``r`` is row ``r``'s), the lesser of the two. A row with
    no entry in the Pi is its concept's own; nothing for a symbol beyond
    the field."""
    from ConceptEvidence import symbols
    concepts = symbols(field.detach())
    width = min(len(concepts), V)
    lanes = concepts.new_zeros(V, *concepts.shape[1:])
    lanes[:width] = concepts[:width]
    alloc = getattr(owner, '_concept_allocator', None)
    pi = None if alloc is None else alloc.symbol_table().pi
    if pi is not None and pi.nnz:
        table = alloc.symbol_table()
        n = pi.nnz
        rows, inputs = pi.entry_row[:n].to(lanes.device), pi.entry_input[:n].to(lanes.device)
        held = (rows >= 0) & (rows < V) & (inputs >= 0) & (inputs < V)
        rows, inputs = torch.where(held, rows, 0), torch.where(held, inputs, 0)
        w = torch.where(held, table.weights()[:n].detach().to(lanes), 0.)[:, None, None]
        x = lanes.index_select(0, inputs).clamp_min(0.)
        powered = torch.where(w == 0, 1., x.pow(w))
        seat = torch.where(held, rows, V)
        product = lanes.new_ones(V + 1, *lanes.shape[1:]).index_reduce(0, seat, powered, 'prod')
        read = lanes.new_zeros(V + 1).index_add(0, seat, held.to(lanes))[:V, None, None] > 0
        lanes = torch.where(read, product[:V], lanes)
    return lanes.amin(-1)


def asked_rows(owner, rows, request, field=None):
    """What each of ``rows`` (basic percepts) is asked, ``[R, B, 2]``, by
    ``request`` ``[V, B, 2]`` at the field ``field``: with the field, each
    symbol's both (:func:`both_of`) added to what it is asked for, then
    :func:`concepts_asked` and :func:`rows_asked`. The look's map and its
    forecast both read it."""
    if field is not None:
        both = both_of(owner, field, len(request)).to(request)
        request = request + torch.stack((both, torch.zeros_like(both)), -1)
    concepts = concepts_asked(owner, request, field)
    return rows_asked(owner.order_zero, rows, concepts)


def salience(owner, bank, request, *, field=None):
    """The salience map of ``request`` ``[V, B, 2]`` (each symbol's two
    lanes: asked for, asked against) over every occurrence of ``bank``: each
    row's ask (:func:`rows_asked`, after :func:`concepts_asked` at the field
    ``field``) for, times its read of the occurrence (:func:`rows_read`)
    taken back through the reading (:func:`through_the_reading`), summed
    over the rows. With the field, each symbol's both (:func:`both_of`) is
    added to what it is asked for."""
    asked = asked_rows(owner, bank.rows, request, field)
    read = through_the_reading(rows_read(owner.basic_percepts, bank).to(asked), bank.token)
    events = (asked[..., 0][:, :, None] * read).sum(0)
    return SalienceMap(torch.where(events >= 0, events, 0.), asked)
