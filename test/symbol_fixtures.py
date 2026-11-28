"""Concepts on store rows, for tests that write the concept store by hand.

A kind reads symbols, one for each concept row (symbol r for row r, its concept the principal). A test that writes
an entry onto a bare store row first records a concept on that row, with the row's symbol, as the store makes it.
"""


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
