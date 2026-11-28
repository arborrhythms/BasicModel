"""Symbols above order zero: no vector, no place; two unsigned rows of a Pi.

Every concept row of the store has its symbol: symbol ``r`` is row ``r``,
made when the row is made, with the row's concept as its principal at
weight one. A symbol has its two lanes, the concept's for and against;
read one step back it is a column of its own (the store's
``delayed_column``). There are no other symbols. A symbol's Pi may cover
neighbouring concepts of the principal's order: each entry of coverage has
a learned weight, which starts at zero, where it contributes nothing. A
symbol's value in a reading is the Pi's product of the lanes of the
concepts it has entries on, each raised to its weight; it holds no code,
place or time. A symbol's index is a column of the concept store
(``ConceptualAttentionLayer``): a kind above order zero reads symbols. The
concepts a symbol's Pi reads are of one order, and its row is a cone over
coordinates of that order's conceptual space (:mod:`SymbolCone`): a
concept falls in it where its code holds what the members share and not
what their nearest neighbours add.
"""
import torch

from Layers import SparsePiLDU


class SymbolTable:
    """The symbols, one for each row of the concept store, and the Pi that
    gives each its two lanes.

    ``brought`` is by symbol: the concept of the row, the symbol's principal
    (``-1`` where the row is not made); ``symbol_of`` is its inverse. The Pi
    is a :class:`SparsePiLDU` (rule 78) whose outputs are the symbols and
    whose inputs are the concepts they read, each by its own symbol's index:
    the principal is its slot's diagonal, at one and not learned, so the Pi
    has a way back (:meth:`back`); an entry of coverage is an entry of U or
    L, learned. Room is fixed at construction.
    """

    ENTRIES_PER_ROW = 8

    def __init__(self, capacity):
        capacity = int(capacity)
        if capacity < 1:
            raise ValueError('the symbol table needs room for a symbol')
        self.capacity = capacity
        self.brought = [-1] * capacity
        self.symbol_of = {}
        self.revision = 0
        self.pi = SparsePiLDU(capacity, capacity, capacity * self.ENTRIES_PER_ROW)

    def __len__(self):
        """The symbols' room: one for each row of the store."""
        return self.capacity

    #: The nearest neighbours whose added coordinates are a cone's against side.
    NEIGHBOURS = 3

    def made(self):
        """The symbols made, in the order of their rows."""
        return [symbol for symbol, concept in enumerate(self.brought) if concept >= 0]

    def principal(self, symbol, concept):
        """Make ``symbol`` (a row of the store) with ``concept``, the row's,
        as its principal at one. A row made again keeps its symbol."""
        symbol, concept = int(symbol), int(concept)
        if not 0 <= symbol < self.capacity:
            raise ValueError(f'row {symbol} lies outside the symbols\' room')
        if self.brought[symbol] == concept:
            return symbol
        if self.brought[symbol] >= 0 or concept in self.symbol_of:
            raise ValueError(f'row {symbol} and concept {concept} each have one symbol')
        self.brought[symbol] = concept
        self.symbol_of[concept] = symbol
        self.pi.add(symbol, symbol, 1.)
        self.revision += 1
        return symbol

    def cover(self, symbol, concept, weight=0.):
        """An entry of coverage of ``symbol``'s Pi on ``concept`` at
        ``weight`` (zero or more; at zero it contributes nothing and is
        learned). ``concept`` has its symbol, and is not the principal.
        Returns the entry."""
        symbol, member = int(symbol), self.symbol_of.get(int(concept))
        if member is None or not 0 <= symbol < self.capacity or self.brought[symbol] < 0:
            raise ValueError(f'symbol {symbol} cannot cover concept {concept}: each needs its row')
        if member == symbol:
            raise ValueError('a symbol\'s principal is not an entry of coverage')
        found = self.pi.find(symbol, member)
        if found is not None:
            return found
        if len(self.pi.inputs_read(symbol)) >= self.ENTRIES_PER_ROW:
            raise OverflowError(f'symbol {symbol} has no room for another entry of coverage')
        entry = self.pi.add(symbol, member, float(weight))
        self.revision += 1
        return entry

    @property
    def covered(self):
        """Whether any symbol's Pi has an entry of coverage."""
        return self.pi.nnz > len(self.symbol_of)

    def of(self, concept):
        """The symbol of ``concept``, or ``None`` where it has no row."""
        return self.symbol_of.get(int(concept))

    def cone(self, owner, symbol):
        """The cone of ``symbol``, ``(for, against)`` over coordinates of its
        members' order (:mod:`SymbolCone`)."""
        from SymbolCone import for_side, against_side, codes_of, neighbours
        members = self.members(symbol)
        codes = codes_of(owner, members)
        weights = for_side(codes)
        return weights, against_side(weights, neighbours(owner, members, weights, self.NEIGHBOURS))

    def holds(self, owner, symbol, concept):
        """Whether ``concept`` falls in ``symbol``'s cone: a member, or a
        concept of the members' order whose code it holds."""
        members = self.members(symbol)
        if int(concept) in members:
            return True
        from SymbolCone import holds, codes_of, same_order
        if not members or not same_order(owner, members[0], concept):
            return False
        weights, against = self.cone(owner, symbol)
        return bool(holds(weights, against, codes_of(owner, [concept]))[0])

    def members(self, symbol):
        """The concepts the symbol's Pi reads: its principal first, then
        the concepts it covers."""
        symbol = int(symbol)
        if not 0 <= symbol < self.capacity or self.brought[symbol] < 0:
            return []
        inputs = self.pi.inputs_read(symbol)
        return [self.brought[symbol]] + [self.brought[i] for i in inputs if i != symbol]

    def reading(self, concept):
        """The symbols whose Pi rows read ``concept``."""
        member = self.symbol_of.get(int(concept))
        return [] if member is None else self.pi.rows_reading(member)

    def entries_on(self, symbol, rows):
        """The Pi's entry of ``symbol`` on each concept of ``rows`` (rows of
        the store, each its concept's symbol), ``-1`` where there is none."""
        found = (self.pi.find(int(symbol), int(row)) for row in rows)
        return [-1 if entry is None else int(entry) for entry in found]

    def weights(self):
        """The Pi's weights, ``[entries]``: W at each entry, the principal's
        one held (it is not learned), an entry of coverage its learned
        weight at zero or more."""
        pi = self.pi
        return pi.w(held=pi.entry_kind == pi.DIAGONAL).clamp_min(0)

    def _inputs(self, concepts):
        return [self.symbol_of.get(int(concept), -1) for concept in concepts]

    def read(self, lanes, concepts, symbols=None):
        """The two lanes of ``symbols`` (every symbol made by default),
        ``[len(symbols), ..., 2]``, from ``lanes[k]``, the two lanes of
        ``concepts[k]`` (``[len(concepts), ..., 2]``). A symbol whose member
        is not among ``concepts`` reads nothing."""
        symbols = self.made() if symbols is None else symbols
        return self.pi(lanes, self._inputs(concepts), list(map(int, symbols)))

    def back(self, lanes, concepts):
        """The way back (rule 78): the two lanes of ``concepts``
        ``[len(concepts), ..., 2]`` from every symbol's, ``lanes``
        ``[capacity, ..., 2]``; exact for a principal that no entry of
        coverage reaches. A concept no symbol reads comes back at one, the
        empty product's."""
        return self.pi.reverse(lanes, self._inputs(concepts))

    def state(self):
        """A plain record of the entries of coverage, ``(symbol, concept,
        weight)``; the principals are the store's rows, made again from
        them."""
        pi = self.pi
        weights = pi.w(occupied_only=True).detach().tolist() if pi.nnz else []
        coverage = [(int(row), self.brought[int(member)], float(weights[entry]))
                    for entry, (row, member) in enumerate(pi._entry_pairs) if row != member]
        return dict(version=2, coverage=coverage)

    def restore(self, state, rows):
        """The table again from ``rows`` (``{row: concept}``, the store's)
        and ``state`` (:meth:`state`)."""
        if state.get('version') != 2:
            raise ValueError('unsupported symbol table checkpoint')
        self.clear()
        for row, concept in sorted(rows.items()):
            self.principal(row, concept)
        coverage = list(state.get('coverage', ()))
        for symbol, concept, _ in coverage:
            self.cover(symbol, concept, 0.)
        with torch.no_grad():
            wanted = {self.pi.find(symbol, self.symbol_of[int(concept)]): float(weight)
                      for symbol, concept, weight in coverage if float(weight)}
            if wanted:
                self.pi._write(wanted)
        self.revision += 1

    def clear(self):
        """No symbol made; the storage is kept."""
        self.brought = [-1] * self.capacity
        self.symbol_of = {}
        with torch.no_grad():
            self.pi.clear()
        self.revision += 1
