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
    returns those symbols' columns (an entry's option is its sign)."""
    columns = []
    for row in rows:
        concept = _record(store, row)
        columns.append(store.column_of_thing(('sym', store.symbol_table.of(concept))))
    return columns


def write_entry(store, row, col, weight):
    """A hand-written entry of W at ``weight`` (its size the weight, its
    sign the option) in the Sigma of ``row``'s order, for tests of the
    readers; the model itself only admits entries at zero and learns them.
    Returns the entry's place among the store's entries."""
    row, col, weight = int(row), int(col), float(weight)
    _, sigma, local = store.sigma_of(row)
    entry = sigma.find(local, col)
    if entry is None:
        sigma.add(local, col, abs(weight), negated=weight < 0)
    else:
        sigma.set_w(entry, weight)
    return store._index[(row, col)]


def weigh(cs, position, weight, *, negated=False):
    """The entry at ``position`` (as the space's writers return it, admitted
    at zero) written by hand at ``weight``, read against where ``negated``;
    ``None`` (a frozen row: nothing admitted) is passed on."""
    if position is None:
        return None
    store = cs._concept_allocator.layer(0)
    weight = -abs(float(weight)) if negated else float(weight)
    return write_entry(store, store._rows[position], store._cols[position], weight)


def entry_factor(store, position):
    """``(Sigma, entry)`` of the store's entry at ``position``: the orders'
    entries are joined in order."""
    position = int(position)
    for sigma in store.orders:
        if position < sigma.nnz:
            return sigma, position
        position -= sigma.nnz
    raise IndexError('no such entry in the store')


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
    return torch.cat([(sigma.value.grad if sigma.value.grad is not None
                       else torch.zeros_like(sigma.value))[:sigma.nnz] for sigma in store.orders])


def store_parameters(store):
    """The learned numbers of every order's Sigma."""
    return [sigma.value for sigma in store.orders]
