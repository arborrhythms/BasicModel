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


def write_entry(store, row, col, weight):
    """A hand-written W at ``weight`` (zero or above) on the pair of
    ``row`` and column ``col`` in the Sigma of ``row``'s order, the pair
    stated first where the row does not read the column, for tests of the
    readers; the model itself begins every weight at random and learns it.
    Where the statement is raised (:meth:`Layers.ConceptStore.state`), the
    entry written is the one the raised row or column holds. Returns the
    entry's place among the store's entries."""
    row, col, weight = int(row), int(col), float(weight)
    _, sigma, local = store.sigma_of(row)
    if sigma.find(local, col) is None:
        position = store.state(row, col)
        row, col = store._rows[position], store._cols[position]
        _, sigma, local = store.sigma_of(row)
    write_place(sigma, local, col, weight)
    return store._index[(row, col)]


def write_place(sigma, row, input, weight):
    """W of ``sigma`` written by hand at ``weight`` where output ``row``
    reads ``input``, which it must read already (:meth:`Layers.SelectedSigma.set_w`:
    its number is solved for that W); a weight below zero only where the
    Sigma is signed (order zero's)."""
    entry = sigma.find(row, input)
    if entry is None:
        raise ValueError(f'output {row} does not read input {input}')
    if float(weight) < 0 and not sigma.presences:
        raise ValueError('a Sigma above order zero has weights at or above zero; write its Not instead')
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
            for k, symbol in enumerate(sigma.table[local].tolist()):
                if symbol not in stated:
                    W[local, k] = 0.


def centre_only(cs, *rows):
    """Each of the order-zero ``rows`` reads the percepts that brought its
    concept alone, each at one: its row of the order-zero Sigma written by
    hand, for tests that read exact numbers. The model begins every one of
    these weights at the random start."""
    sigma = cs.install_order_zero()
    with torch.no_grad():
        W = sigma.value.view(sigma.nOutput, sigma.K)
        for row in rows:
            W[int(row)] = 0.
            W[int(row), cs.concept_percepts(int(row))] = 1.


def brought_at_one(owner):
    """Each order-zero concept's weight on the row of every basic percept
    that brought it written by hand at one, every other weight kept, for
    tests whose way back reads a concept's own row; the model begins every
    weight at the random start."""
    from Spaces import _concept_alloc_of
    sigma = owner.install_order_zero()
    with torch.no_grad():
        for percept, row in _concept_alloc_of(owner).brought.items():
            sigma.value[int(row) * sigma.K + int(percept)] = 1.


def weigh(cs, position, weight, *, not_value=None):
    """The entry at ``position`` (as the space's writers return it) written
    by hand at ``weight``, and with ``not_value`` its symbol's Not number
    (:func:`write_not`: -1 reads the pair exchanged); ``None`` (a frozen
    row: nothing stated) is passed on."""
    if position is None:
        return None
    store = cs._concept_allocator.layer(0)
    position = write_entry(store, store._rows[position], store._cols[position], float(weight))
    if not_value is not None:
        write_not(store, position, not_value)
    return position


def write_not(store, position, value):
    """The Not number of the floating symbol of the store's entry at
    ``position`` written by hand at ``value`` (in -1 to 1: one reads the
    pair as it is, -1 exchanged), for tests of the readers; the model
    begins each at one and learns it. Returns the symbol."""
    if not -1. <= float(value) <= 1.:
        raise ValueError('a Not number is in -1 to 1')
    sigma, place = store.entry_place(position)
    symbol = int(sigma.table.reshape(-1)[place])
    with torch.no_grad():
        store.not_layer.value[symbol] = float(value)
    return symbol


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
    """The learned numbers of every order's Sigma and of the Not."""
    return [sigma.value for sigma in store.orders] + list(store.not_layer.parameters())
