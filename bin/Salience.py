"""The salience map: a request over concepts carried down onto every
occurrence of a sentence's percept bank by the ways back of the layers of
the way up (rule 79, §19.121).

The way up is the first Pi (a basic percept's row read from the ``.what`` of
an occurrence, or, a place's row, from its ``.where`` and ``.when``), the
Not and the Sigma of order zero, and above it, at each higher order, the
symbols' Pi, the Not and the kinds' Sigma (:func:`ConceptSpread.structure`).
The way down is the model's way back (:func:`reverse`), the one the
reconstruction takes too (:func:`FieldReverse._reverse_core`):

* the request is over concepts: entry ``r`` is concept row ``r``'s ask, of
  any order;
* above order zero a concept's ask reaches the order-zero concepts by the
  transposes of the structure above them (:func:`_down`): a kind's Sigma
  passed by its weights, a Not entry passing the share to the other lane,
  a symbol to its members by the symbols' Pi read back, its weight times
  the product of its other members' values. A model with no symbols has no
  symbols' Pi, and the same code runs;
* the order-zero Sigma is passed by its way back
  (:meth:`Layers.SparseSigmaLDU.back_rows`), each lane on its own: what
  each row of the first Pi is asked, a lane's result below nothing asking
  the row's other lane;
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
concept's both, the lesser of its two lanes over the whole field
(:func:`both_of`), asked for. A broad map lights a concept on both lanes; a
map narrowed to one thing lights one.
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
    """The way down of the structure above the basic percepts' members,
    ``[N, B, readings, 2]``: each node's own ``request`` ``[V, B, readings,
    2]`` at the concepts, with what reaches it from the rows that read it.
    ``values`` ``[N, B, readings, 2]`` the field's values at the nodes, read
    at a symbol's members (a symbol passes each member its weight times the
    product of its other members' values: the symbols' Pi read back); a
    Sigma passes each entry its weight, a Not entry to the other lane.
    ``depth`` steps down, enough for the structure's orders; there is no
    test on the host for an earlier end. ``nodes`` (sorted) are the
    structure's nodes that the node axis holds, all of them where not given;
    a node on no edge passes nothing down. The weights keep their gradient,
    so that a cost on what comes down teaches every order it passes."""
    from Symbols import SymbolTable
    B, readings = request.shape[1], request.shape[2]
    keep = graph.child < graph.part_start
    parent, child = torch.where(keep, graph.parent, 0), torch.where(keep, graph.child, 0)
    weight = torch.where(keep, graph.weight, 0.).to(request)
    negated = graph.negated & keep
    symbol = (parent >= graph.concepts) & (parent < graph.percept_start) & keep
    # Never below zero; at exactly zero the derivative passes, so that a
    # request that starts at nothing can be taught (as signed_lanes).
    asked = torch.where(request >= 0, request, 0.)
    if nodes is None:
        N = graph.size
        source = request.new_zeros(N, B, readings, 2)
        source[:graph.concepts] = asked[:graph.concepts]
    else:
        N = len(nodes)
        concept = (nodes < graph.concepts)[:, None, None, None]
        source = torch.where(concept, asked.index_select(0, nodes.clamp_max(graph.concepts - 1)), 0.)
        parent, child = torch.searchsorted(nodes, parent), torch.searchsorted(nodes, child)
    # Each edge's factor is the same at every step: its weight and, at a Pi,
    # the product of the other members' values. It reads no request, so it
    # is made once.
    with torch.no_grad():
        # Each member's value raised to its weight, as the way up reads it: an
        # entry at weight zero is a factor of one.
        w = weight.detach()[:, None, None, None]
        x = values.index_select(0, child).to(request).clamp_min(0.)
        powered = torch.where(w == 0, 1., x.pow(w))
        others = _product_of_others(parent, powered, symbol, SymbolTable.ENTRIES_PER_ROW)
    factor = torch.where(symbol[:, None, None, None], others, 1.) * weight[:, None, None, None]
    grad = source
    for _ in range(depth):
        grad = _step(grad, factor, parent, child, negated, source)
    return grad


def _step(grad, factor, parent, child, negated, source):
    """``source`` plus each edge's parent share, carried to its child."""
    lanes = grad.index_select(0, parent)
    lanes = torch.where(negated[:, None, None, None], lanes.flip(-1), lanes)
    return source.index_add(0, child, lanes * factor)


def tops(owner, lit):
    """Where each concept is one that nothing above reads, ``[V, ...]``,
    of ``lit`` ``[V, ...]`` (which concepts the reading reached, each
    stream and reading apart): a concept is read from above where a symbol
    that holds it (the symbols' Pi) is read, by an entry of a Sigma of a
    size above nothing, from a concept the reading reached. Every concept
    is one where nothing above order zero is reached."""
    import ConceptSpread
    graph = ConceptSpread.structure(owner, lit.device)
    V, N = graph.concepts, graph.percept_start
    trailing = (1,) * (lit.ndim - 1)
    with torch.no_grad():
        live = (graph.child < N) & (graph.parent < N) & (graph.weight != 0)
        from_symbol = (graph.parent >= V) & (graph.parent < N)
        reached = lit.new_zeros(N + 1, *lit.shape[1:], dtype=torch.float)
        reached[:V] = lit[:V].to(reached)
        reader = live & ~from_symbol
        by = reached.index_select(0, torch.where(reader, graph.parent, N)) * reader.reshape(-1, *trailing)
        read = torch.zeros_like(reached).index_add(0, torch.where(reader, graph.child, N), by)
        holder = live & from_symbol
        by = (read.index_select(0, torch.where(holder, graph.parent, N)) > 0).to(read) * holder.reshape(-1, *trailing)
        above = torch.zeros_like(reached).index_add(0, torch.where(holder, graph.child, N), by)
    return above[:V] == 0


def concepts_asked(owner, request, field=None):
    """Each concept's request with what reaches it from above order zero,
    ``[V, B, 2]``: the request over concepts ``request`` ``[V, B, 2]``
    (entry ``r`` concept row ``r``'s ask, of any order) taken down the
    first stage of :func:`reverse` (:func:`above`), each concept's ask read
    at the reading where it is greatest."""
    return above(owner, *_at_concepts(owner, request, field)).amax(2)


def _at_concepts(owner, request, field):
    """``request`` ``[V, B, 2]`` at every reading of ``field`` ``[S, B,
    readings, 2]`` (one reading where none is given), ``[V, B, readings,
    2]``, and the field's values there, detached (``None`` without it)."""
    V = owner.nVectors
    values = None
    if field is not None:
        width = min(len(field), V)
        values = request.new_zeros(V, request.shape[1], field.shape[2], 2)
        values[:width] = field[:width].detach().to(values)
    readings = 1 if values is None else values.shape[2]
    own = request.new_zeros(V, *request.shape[1:])
    own[:min(V, len(request))] = request[:V]
    return own[:, :, None].expand(-1, -1, readings, -1), values


def above(owner, concepts, values=None):
    from CandidateGrowth import read_streams
    return read_streams(owner, lambda: _above(owner, concepts, values), axis=1)


def _above(owner, asked, values=None):
    """The first stage of :func:`reverse`: the concepts of every order
    ``asked`` ``[V, B, readings, 2]`` (two lanes each) carried down by
    :func:`_down` on the structure above order zero (the kinds' Sigma, the
    Not and the symbols' Pi of each higher order; not the order-zero
    Sigma's nor the first Pi's edges), ``[V, B, readings, 2]``: each
    concept's own with what reaches it from the concepts that read it.
    ``values`` ``[V, B, readings, 2]``, the field's values, gives a Pi's
    members their values; where it is not given a Pi passes each member its
    weight."""
    import ConceptSpread
    device = asked.device
    V = owner.nVectors
    graph = ConceptSpread.structure(owner, device)
    upper = (graph.child < graph.percept_start) & (graph.parent < graph.percept_start)
    graph = replace(graph, parent=torch.where(upper, graph.parent, 0),
                    child=torch.where(upper, graph.child, 0),
                    weight=torch.where(upper, graph.weight, 0.), negated=graph.negated & upper)
    if not len(graph.parent):
        return torch.where(asked >= 0, asked, 0.)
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
    return grad[:V]


def rows_asked(sigma, rows, concepts, *, charted=False):
    """What each of ``rows`` (basic percepts) is given, ``[R, ..., 2]``, by
    the order-zero Sigma's way back of each lane of the concepts'
    ``concepts`` ``[V, ..., 2]``: a lane's result below nothing goes to the
    row's other lane (the Not's). A row no concept reads is given nothing.
    The way back is the Sigma's own (:meth:`Layers.SparseSigmaLDU.back_rows`);
    ``charted``, the concepts are values the Sigma's chart gave, undone
    first, as :meth:`Layers.SparseSigmaLDU.reverse` undoes it."""
    R = len(rows)
    if not R:
        return concepts.new_zeros(R, *concepts.shape[1:])
    n = min(len(concepts), sigma.nOutput)
    every = concepts.new_zeros(sigma.nOutput, *concepts.shape[1:])
    every[:n] = concepts[:n]
    if charted and sigma.nonlinear:
        from Layers import bounded_atanh, EPS_LOG
        every = bounded_atanh(every, EPS_LOG)
    asked = sigma.back_rows(every, rows)
    from Layers import signed_lanes
    f, a = signed_lanes(asked[..., 0]), signed_lanes(asked[..., 1])
    return torch.stack((f[..., 0] + a[..., 1], f[..., 1] + a[..., 0]), -1)


def reverse(owner, concepts, rows, *, values=None, charted=False):
    """The model's way back from the concepts to the basic percepts, the one
    that attention's request and the reconstruction both take: the concepts
    of every order ``concepts`` ``[V, B, readings, 2]`` carried down above
    order zero (:func:`above`: each higher order's Sigma, Not and symbols'
    Pi read back), then by the order-zero Sigma's way back to ``rows``
    (:func:`rows_asked`), ``[R, B, readings, 2]``. ``values`` gives the
    symbols' Pi its members' values; ``charted`` as in :func:`rows_asked`.
    Every weight it passes keeps its gradient."""
    return rows_asked(owner.order_zero, rows, above(owner, concepts, values), charted=charted)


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


def both_of(field, V):
    """Each concept's both ``[V, B]`` from the field ``[S, B, readings, 2]``
    as it stands: each concept's two lanes the greatest over the readings
    (:func:`ConceptEvidence.symbols`), the lesser of the two; nothing for a
    concept beyond the field."""
    from ConceptEvidence import symbols
    concepts = symbols(field.detach())
    width = min(len(concepts), V)
    lanes = concepts.new_zeros(V, *concepts.shape[1:])
    lanes[:width] = concepts[:width]
    return lanes.amin(-1)


def asked_rows(owner, rows, request, field=None):
    """What each of ``rows`` (basic percepts) is asked, ``[R, B, 2]``, by
    ``request`` ``[V, B, 2]`` at the field ``field``: with the field, each
    concept's both (:func:`both_of`) added to what it is asked for, then
    the model's way back (:func:`reverse`), each row's ask the greatest over
    the readings. The look's map and its forecast both read it."""
    if field is not None:
        both = both_of(field, len(request)).to(request)
        request = request + torch.stack((both, torch.zeros_like(both)), -1)
    asked, values = _at_concepts(owner, request, field)
    return reverse(owner, asked, rows, values=values).amax(2)


def salience(owner, bank, request, *, field=None):
    """The salience map of ``request`` ``[V, B, 2]`` (each concept's two
    lanes: asked for, asked against) over every occurrence of ``bank``: each
    row's ask by the model's way back (:func:`asked_rows`, :func:`reverse`, at
    the field ``field``) for, times its read of the occurrence (:func:`rows_read`)
    taken back through the reading (:func:`through_the_reading`), summed
    over the rows. With the field, each concept's both (:func:`both_of`) is
    added to what it is asked for."""
    asked = asked_rows(owner, bank.rows, request, field)
    read = through_the_reading(rows_read(owner.basic_percepts, bank).to(asked), bank.token)
    events = (asked[..., 0][:, :, None] * read).sum(0)
    return SalienceMap(torch.where(events >= 0, events, 0.), asked)
