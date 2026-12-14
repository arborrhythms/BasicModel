"""Concepts on store rows, for tests that write the concept store by hand.

A kind reads symbols, one for each concept row (symbol r for row r, its concept the principal). A test that writes
an entry onto a bare store row first records a concept on that row, with the row's symbol, as the store makes it.
"""
import torch



def readable(cs, *rows):
    """Each of ``rows`` holds a concept: a row that holds none is recorded
    as holding concept ``1_000_000 + row``, a record of the store alone (no
    allocation), as the hand-written fixtures took the row to be a concept,
    and the row's symbol is made. Returns the rows."""
    store = cs._concept_allocator.layer(0)
    for row in rows:
        _record(store, row)
    return rows


def _record(store, row):
    """The concept of ``row`` (recorded where it holds none) with its symbol."""
    row = int(row)
    key = store._tensor_row_keys.get(row)
    if key is None:
        key = ('concept', 1_000_000 + row)
        store._tensor_rows[key] = row
        store._tensor_row_keys[row] = key
    concept = key[1] if isinstance(key, tuple) else key
    store.symbol_table.principal(row, int(concept))
    return int(concept)


def symbol_columns(cs, reader, *rows):
    """The store's columns by which ``reader`` reads each of ``rows``
    (through :meth:`ConceptualSpace.things_reading`: each row's own
    symbol)."""
    store = cs._concept_allocator.layer(0)
    readable(cs, *rows)
    return [store.column_of_thing(thing) for row in rows
            for thing in cs.things_reading(reader, row)]


def store_columns(store, *rows):
    """On a bare store (no space): each of ``rows`` holds a concept
    (recorded as ``1_000_000 + row`` where it holds none) and its symbol;
    returns those symbols' columns."""
    columns = []
    for row in rows:
        concept = _record(store, row)
        columns.append(store.column_of_thing(('sym', store.symbol_table.of(concept))))
    return columns


def write_entry(store, row, col, weight, *, negated=False):
    """A hand-written weight ``weight`` (at or above zero) on the pair of
    ``row`` and column ``col`` in the Sigma of ``row``'s order, the pair
    stated first where the row does not read the column, for tests of the
    readers; the model itself begins every weight at random and learns it.
    ``negated`` True: on the column's not-value (a denial), False: on its
    value (:func:`write_place`). Where the statement is raised
    (:meth:`Layers.ConceptStore.state`), the entry written is the one the
    rung holds. Returns the entry's place among the store's entries."""
    row, col, weight = int(row), int(col), float(weight)
    _, sigma, local = store.sigma_of(row)
    if sigma.find(local, col) is None:
        position = store.state(row, col)
        row, col = store._rows[position], store._cols[position]
        _, sigma, local = store.sigma_of(row)
    write_place(sigma, local, col, weight, negated=negated)
    return store._index[(row, col)]


def write_place(sigma, row, input, weight, *, negated=False):
    """The weight of ``sigma`` written by hand at ``weight`` (at or above
    zero) where output ``row`` reads ``input``, which it must read already
    (:meth:`Layers.SelectedSigma.set_w`: its number is solved for that
    weight), at the first place of its list that reads it. ``negated``
    True: on the input's not-value, a denial; False: on its value; where
    that place reads the other side, the place of the same symbol on the
    side asked, where the row has one; else the first place reads this one (:meth:`Layers.SelectedSigma.twin`), unless it
    is the row's diagonal, which reads the value: then the not-value is read
    beside it (:meth:`Layers.SelectedSigma.add_read`): the diagonal is
    written at nothing (below the floor learning holds it at) and the
    not-value at ``weight``, so that the input is read at ``-weight``, the
    slot's ``d`` (which the not-value of its own symbol joins) at
    ``-weight``."""
    negated = bool(negated)
    # The first place of the row's list that reads the input (a stated one
    # comes first), on the side asked.
    entry = sigma.find(row, input)
    if entry is not None and bool(sigma.place_negated[entry]) != negated:
        other, entry = entry, None
        flat = sigma.table.view(-1)
        # The row may read that place's symbol on the side asked too.
        same = (sigma.table[int(row)] == sigma.twin_of(flat[other])).nonzero().flatten()
        if sigma.place_kind[other] == sigma.DIAGONAL:
            symbol = int(flat[other])
            entry = int(row) * sigma.K + int(same[0]) if len(same) else sigma.add_read(row, symbol + sigma.nSymbols)
            sigma.set_w(other, 0.)
            return sigma.set_w(entry, float(weight))
        entry = int(row) * sigma.K + int(same[0]) if len(same) else sigma.twin(other)
    if entry is None:
        raise ValueError(f'output {row} does not read input {input}')
    return sigma.set_w(entry, float(weight))


def only_stated(store, *rows):
    """Each of ``rows`` reads its stated columns alone: every other place of
    its list written by hand at nothing, for tests that read the weights
    they wrote."""
    for row in rows:
        _, sigma, local = store.sigma_of(row)
        stated = set(store.stated[int(row)].tolist()) - {-1}
        with torch.no_grad():
            W = sigma.value.view(sigma.nOutput, sigma.K)
            for k, symbol in enumerate(sigma.symbol_list()[local].tolist()):
                if symbol not in stated:
                    W[local, k] = 0.
                    if sigma.four_routes is not None:
                        sigma.four_routes[local * sigma.K + k].zero_()


def wire_percepts(cs, row, *inputs):
    """The order-zero ``row``'s list written by hand: it reads ``inputs``
    (basic percepts' rows, or their rows one step back, each its value; a
    row plus the Sigma's inputs, its not-value) alone, the first its
    slot's diagonal where no other slot holds it, each number at its start,
    for tests of the readers; the model's lists are its wiring's. Returns
    the order-zero Sigma."""
    sigma = cs.install_order_zero()
    table = torch.full((1, sigma.K), -1, dtype=torch.long)
    table[0, :len(inputs)] = torch.tensor([int(i) for i in inputs], dtype=torch.long)
    sigma.select([int(row)], table)
    return sigma


def wire_more(cs, row, *inputs):
    """The order-zero ``row``'s list with ``inputs`` added by hand where it
    does not read them, each new number at its start, the rest kept (a full
    list giving up its last places, never its first), for tests of the
    readers. Returns the order-zero Sigma."""
    sigma = cs.install_order_zero()
    held = sigma.reads(int(row))
    read = set(sigma.symbols_read(int(row)))
    added = [int(i) for i in inputs if int(i) not in read]
    if added:
        # A full list keeps its first (the concept's own) and gives up its last.
        kept = held[:1] + held[1:][:max(0, sigma.K - 1 - len(added))]
        wire_percepts(cs, row, *kept[:1], *added, *kept[1:])
    return sigma


def centre_only(cs, *rows):
    """Each of the order-zero ``rows`` reads the percepts that brought its
    concept alone, each at one: its list and its row of the order-zero Sigma
    written by hand, for tests that read exact numbers. The model wires each
    row and begins every one of these weights at the random start."""
    for row in rows:
        percepts = cs.concept_percepts(int(row))
        sigma = wire_percepts(cs, row, *percepts)
        for percept in percepts:
            write_place(sigma, int(row), percept, 1.)


def brought_at_one(owner):
    """Each order-zero concept's weight on the row of every basic percept
    that brought it written by hand at one, every other weight kept, for
    tests whose way back reads a concept's own row; the model begins every
    weight at the random start."""
    from Spaces import _concept_alloc_of
    sigma = owner.install_order_zero()
    with torch.no_grad():
        for percept, row in _concept_alloc_of(owner).brought.items():
            # Order zero can be pivotless. Address the percept the concept
            # actually reads in either layout.
            write_place(sigma, int(row), int(percept), 1.)


def weigh(cs, position, weight, *, negated=False):
    """The entry at ``position`` (as the space's writers return it) written
    by hand at ``weight``, at or above zero (``negated``: on its column's
    not-value, a denial; :func:`write_place`); ``None`` (a frozen row:
    nothing stated) is passed on."""
    if position is None:
        return None
    store = cs._concept_allocator.layer(0)
    return write_entry(store, store._rows[position], store._cols[position], float(weight), negated=negated)


def entry_factor(store, position):
    """``(Sigma, place)`` of the store's entry at ``position``."""
    return store.entry_place(position)


def entry_grads(output, store, positions, **kwargs):
    """The gradient of ``output`` on the learned number of each of the
    store's entries at ``positions`` (each order's Sigma's factor)."""
    held = [entry_factor(store, p) for p in positions]
    sigmas = list(dict.fromkeys(sigma for sigma, _ in held))
    grads = torch.autograd.grad(output, [s.value for s in sigmas], allow_unused=True, **kwargs)
    by = {id(s): (g if g is not None else torch.zeros_like(s.value)) for s, g in zip(sigmas, grads)}
    return torch.stack([by[id(sigma)][entry] for sigma, entry in held])


def entry_values(store, positions):
    """W at each of the store's entries at ``positions``."""
    values = store.values
    return values.index_select(0, torch.as_tensor(list(positions), dtype=torch.long, device=values.device))


def joined_grad(store):
    """Each of the store's entries' gradient, as its entries are joined
    (each order's Sigma's factor); ``None`` where no order has one."""
    if all(sigma.value.grad is None for sigma in store.orders):
        return None
    parts = []
    for sigma in store.orders:
        grad = sigma.value.grad if sigma.value.grad is not None else torch.zeros_like(sigma.value)
        parts.append(grad.index_select(0, torch.as_tensor(list(sigma.live_entries()), dtype=torch.long,
                                                          device=grad.device)))
    return torch.cat(parts)


def store_parameters(store):
    """The learned numbers of every order's Sigma."""
    return [sigma.four_routes if sigma.four_routes is not None else sigma.value for sigma in store.orders]
