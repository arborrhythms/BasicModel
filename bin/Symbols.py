"""Symbols above order zero have two unsigned Pi rows. Their row numbers locate
them on the subjective Z-axis in WhereRegistry.

Every row of the concept store has its symbol: symbol ``r`` is row ``r``,
made when the row is made, a pass-through of that row at weight one. A
ladder's rung and a tied concept have theirs as every other row does. A
row of a named concept gives its symbol that concept as its name; a rung
carries its ladder's concept, already the name of the ladder's first row,
and a tied concept has none, so the symbol of either is its row alone. A
symbol has its two lanes, the row's for and against; read one step back
it is a column of its own (the store's ``delayed_column``). There are no
other symbols. What a symbol covers is its Pi row's entries, kept in no
list beside them: an entry is admitted where a member is stated or
observed, begins at the start of a learned number and is learned; an
entry learned down to zero is a factor of one going up and going down. A
symbol's value in a reading is the Pi's product of the lanes selected
from the rows it reads, each raised to its weight; it holds no code, place
or time. A symbol's index is a column of the concept store
(``ConceptStore``): a kind above order zero reads symbols. The concepts a
symbol's Pi reads are of one order, and its row is a cone over coordinates
of that order's conceptual space (:mod:`SymbolCone`): a concept falls in
it where its code holds what the members share and not what their nearest
neighbours add.
"""
import torch
from HostReads import free

from Layers import SparsePiLDU


class SymbolTable:
    """The symbols, one for each row of the concept store, and the Pi that
    gives each its two lanes.

    The Pi is a :class:`SparsePiLDU` (rule 78) whose outputs are the
    symbols and whose inputs are the rows they read, each by its own
    symbol's index (input ``i`` is row ``i``): a symbol's principal is its
    own row, its slot's diagonal, at one and not learned, so the Pi has a
    way back (:meth:`back`); any other entry is an entry of U or L,
    learned. ``brought`` is by symbol: the name of its row, the concept the
    row names, ``-1`` for a row that names none (a ladder's rung, a tied
    concept, a row not made); ``symbol_of`` is its inverse, each named
    concept's own row. Neither says what a symbol covers: that is the Pi's
    entries alone. Room is fixed at construction.
    """

    ENTRIES_PER_ROW = 8

    def __init__(self, capacity, *, field_rows=False):
        capacity = int(capacity)
        if capacity < 1:
            raise ValueError('the symbol table needs room for a symbol')
        self.capacity = capacity
        self.brought = [-1] * capacity
        self.symbol_of = {}
        self._made = [False] * capacity
        self._count = 0
        self.revision = 0
        from util import TheXMLConfig
        # DEPRECATED(remove) 2026-12-21: ``sigmaPiVersion`` below 4 and the classes it selects.
        if int(TheXMLConfig.get('architecture.sigmaPiVersion', default=4)) >= 4:
            from SigmaPi4 import SparsePi4
            self.pi = SparsePi4(
                capacity, capacity, capacity * self.ENTRIES_PER_ROW,
                naive=bool(TheXMLConfig.get('architecture.naive', default=False)),
                n_candidates=0 if field_rows else int(TheXMLConfig.get('architecture.candidateNodes', default=8)))
        else:
            self.pi = SparsePiLDU(capacity, capacity, capacity * self.ENTRIES_PER_ROW)

    def __len__(self):
        """The symbols' room: one for each row of the store."""
        return self.capacity

    #: The nearest neighbours whose added coordinates are a cone's against side.
    NEIGHBOURS = 3

    def made(self):
        """The symbols made, in the order of their rows."""
        return [symbol for symbol, made in enumerate(self._made) if made]

    def is_made(self, symbol):
        """Whether the symbol of row ``symbol`` is made."""
        symbol = int(symbol)
        return 0 <= symbol < self.capacity and self._made[symbol]

    def principal(self, symbol, concept=-1):
        """Make ``symbol`` (a row of the store), a pass-through of its own
        row at one; ``concept`` is the concept the row names (``-1``: none,
        a ladder's rung or a tied concept). A row made again with the same
        name keeps its symbol."""
        symbol, concept = int(symbol), int(concept)
        if not 0 <= symbol < self.capacity:
            raise ValueError(f'row {symbol} lies outside the symbols\' room')
        if self._made[symbol] and self.brought[symbol] == concept:
            return symbol
        if self._made[symbol] or (concept >= 0 and concept in self.symbol_of):
            raise ValueError(f'row {symbol} and concept {concept} each have one symbol')
        self._made[symbol] = True
        self._count += 1
        if concept >= 0:
            self.brought[symbol] = concept
            self.symbol_of[concept] = symbol
        self.pi.add(symbol, symbol, 1.)
        self.revision += 1
        return symbol

    @property
    def covered(self):
        """Whether any symbol's Pi holds an entry beyond its principal's (an
        entry learned down to zero is a factor of one, read as such)."""
        return self.pi.nnz > self._count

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

    def member_rows(self, symbol):
        """The rows the symbol's Pi has an entry on: its own first, then each
        other, whatever its weight, read off the Pi (input ``i`` is row
        ``i``)."""
        symbol = int(symbol)
        if not self.is_made(symbol):
            return []
        if not self.covered or len(self.pi._rows.of(symbol)) <= 1:
            return [symbol]
        return [symbol] + [i for i in self.pi.inputs_read(symbol) if i != symbol]

    def members(self, symbol):
        """The concepts the rows of :meth:`member_rows` name, in that
        order; a row that names none (a ladder's rung, a tied concept)
        gives none."""
        return [self.brought[row] for row in self.member_rows(symbol) if self.brought[row] >= 0]

    def reading(self, concept):
        """The symbols whose Pi has an entry on ``concept``'s row (its own
        symbol always)."""
        member = self.symbol_of.get(int(concept))
        if member is None:
            return []
        return list(self.pi.rows_reading(member))

    def entries_on(self, symbol, rows):
        """The Pi's entry of ``symbol`` on each of ``rows`` (rows of the
        store, each its own symbol's input), ``-1`` where there is none."""
        found = (self.pi.find(int(symbol), int(row)) for row in rows)
        return [-1 if entry is None else int(entry) for entry in found]

    def weights(self):
        """The Pi's weights, ``[entries]``: W at each entry, the principal's
        one held (it is not learned), every other entry its learned weight
        at zero or more."""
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

    def admit(self, symbol, concept, weight=None, *, lanes=(0, 1)):
        """An entry of ``symbol``'s Pi on ``concept``'s row, where a member is
        stated or observed: begun at the start of a learned number
        (:meth:`Layers.Layer.random_start`, at zero or more under the Pi's
        law) and learned, or at ``weight`` where a statement or a checkpoint
        gives one. Both have their rows; ``concept`` is not the principal.
        ``lanes`` gives the input lane for each of the two output products
        (0 for, 1 against). An entry already there keeps its weight unless
        ``weight`` is given. Returns the entry."""
        symbol, member = int(symbol), self.symbol_of.get(int(concept))
        if member is None or not self.is_made(symbol):
            raise ValueError(f'symbol {symbol} cannot read concept {concept}: each needs its row')
        if member == symbol:
            raise ValueError('a symbol\'s principal is read at one')
        if weight is not None and not float(weight) >= 0:
            raise ValueError('a Pi\'s entries other than its diagonal are at zero or more')
        lanes = tuple(lanes)
        if len(lanes) != 2 or any(lane not in (0, 1) for lane in lanes):
            raise ValueError('a Pi member needs one input lane per output lane')
        entry = self.pi.find(symbol, member)
        if entry is None:
            if len(self.pi.inputs_read(symbol)) >= self.ENTRIES_PER_ROW:
                raise OverflowError(f'symbol {symbol} has no room for another entry')
            if weight is None:
                from Layers import Layer
                weight = Layer.random_start((), inputs=self.ENTRIES_PER_ROW).abs()
            entry = self.pi.add(symbol, member, float(weight))
        elif weight is not None:
            self.pi.set_w(entry, float(weight))
        self.pi.lane_sources[entry] = self.pi.lane_sources.new_tensor(lanes)
        self.revision += 1
        return entry

    def state(self):
        """A plain record of the entries beyond the principals, ``(symbol,
        concept, weight, lanes)``; the principals are the store's rows, made again
        from them."""
        pi = self.pi
        weights = pi.w(occupied_only=True).detach().tolist() if pi.nnz else []
        lanes = pi.lane_sources[:pi.nnz].tolist()
        coverage = []
        pending = []
        for entry, (symbol, member) in enumerate(pi._entry_pairs):
            if not self.is_made(symbol) or self.brought[member] < 0 and symbol != member:
                pending.append((symbol, member, weights[entry], tuple(lanes[entry])))
            elif symbol != member:
                record = (symbol, self.brought[member], weights[entry])
                if lanes[entry] != [0, 1]:
                    record += (tuple(lanes[entry]),)
                coverage.append(record)
        state = dict(version=2, coverage=coverage)
        if pending:
            state['pending_entries'] = pending
        return state

    def restore(self, state, rows):
        """The table again from ``rows`` (``{row: concept}``, the store's;
        ``-1``: a row that names no concept) and ``state`` (:meth:`state`):
        a symbol for each row, then the coverage."""
        if state.get('version') != 2:
            raise ValueError('unsupported symbol table checkpoint')
        self.clear()
        for row, concept in sorted(rows.items()):
            self.principal(row, concept)
        for symbol, member, weight, lanes in state.get('pending_entries', ()):
            entry = self.pi.add(symbol, member, weight)
            self.pi.lane_sources[entry] = self.pi.lane_sources.new_tensor(lanes)
        for record in state.get('coverage', ()):
            symbol, concept, weight = record[:3]
            self.admit(symbol, concept, weight, lanes=record[3] if len(record) == 4 else (0, 1))
        self.revision += 1

    def clear(self):
        """No symbol made; the storage is kept."""
        self.brought = [-1] * self.capacity
        self.symbol_of = {}
        self._made = [False] * self.capacity
        self._count = 0
        with torch.no_grad():
            self.pi.clear()
        self.revision += 1


# Keep the tile boundary opaque in both AOT graphs. Horizontal fusion
# across all coordinate tiles would retain the full seat-by-place volume.
_POOL_VOLUME_LIMIT = 1 << 20
_POOL_NOGRAD_VOLUME_LIMIT = 16 << 20


def _field_pool_core(codes: torch.Tensor, lanes: torch.Tensor) -> torch.Tensor:
    coordinates = codes.to(lanes).clamp(0, 1).reshape(
        *codes.shape[:-1], *([1] * (lanes.ndim - codes.ndim + 1)), codes.size(-1))
    activity = lanes.clamp(0, 1).unsqueeze(-1)
    return 1 - (1 - activity * coordinates).prod(0)


def _pool_field_nograd(a: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    width = c.size(-1)
    tile = 32 if torch.compiler.is_compiling() else max(1, min(width, _POOL_NOGRAD_VOLUME_LIMIT // max(1, a.numel())))
    # A variable split count guards every inventory change during capture.
    if tile >= width:
        return 1 - (1 - a * c).prod(0)
    workspace = a.new_empty(a.numel() * tile)
    one = a.new_ones(())
    parts = []
    for part in c.split(tile, -1):
        w = part.size(-1)
        factors = workspace[:a.numel() * w].view(*a.shape[:-1], w)
        torch.mul(a, part, out=factors)
        torch.sub(one, factors, out=factors)
        parts.append(1 - factors.prod(0))
    return torch.cat(parts, -1)


def _pool_tile(a):
    return 32 * max(1, min(4, _POOL_VOLUME_LIMIT // max(1, a.numel() * 32)))


def _pool_sub_tile(a, limit):
    return max(1, min(limit, _POOL_VOLUME_LIMIT // max(1, a.numel())))


@torch.library.custom_op("basicmodel::pool_field", mutates_args=())
def _pool_field(a: torch.Tensor, c: torch.Tensor, orders: int) -> torch.Tensor:
    # Use a single workspace for all seat-by-place products. A flat
    # prefix keeps the last, short tile contiguous for the reduction.
    tile = _pool_sub_tile(a, _pool_tile(a))
    workspace = a.new_empty(a.numel() * min(tile, c.size(-1)))
    one = a.new_ones(())
    parts = []
    for part in c.split(tile, -1):
        width = part.size(-1)
        factors = workspace[:a.numel() * width].view(*a.shape[:-1], width)
        torch.mul(a, part, out=factors)
        torch.sub(one, factors, out=factors)
        parts.append(1 - factors.prod(0))
    return torch.cat(parts, -1)


@_pool_field.register_fake
def _field_shape(a, c, orders):
    return a.new_empty((*a.shape[1:-1], c.shape[-1]))


@torch.library.custom_op("basicmodel::pool_field_grad", mutates_args=())
def _pool_field_grad(a: torch.Tensor, c: torch.Tensor, dy: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return _tiled_pool_vjp(a, c, dy, cpu_shortcut=free(a))


@torch.library.custom_op("basicmodel::pool_activity_grad", mutates_args=())
def _pool_activity_grad(a: torch.Tensor, c: torch.Tensor, dy: torch.Tensor, orders: int) -> torch.Tensor:
    return _tiled_pool_vjp(a, c, dy, cpu_shortcut=free(a), orders=orders)[0]


@_pool_activity_grad.register_fake
def _activity_shape(a, c, dy, orders):
    return a.new_empty(a.shape)


def _tiled_pool_vjp(a, c, dy, *, cpu_shortcut, orders=0):
    """Keep SplitBackward order, including its choice of derivative at a zero."""
    da = a.new_zeros(a.shape)
    dc = None if orders else c.new_empty(c.shape)
    # Batch independent 32-column products, but retain SplitBackward's
    # reduction order and its per-group choice at exact saturation.
    tile = _pool_tile(a)
    full = c.size(-1) // 32 * 32
    spans = [(i, min(i + tile, full)) for i in range(0, full, tile)]
    if full < c.size(-1):
        spans.append((full, c.size(-1)))
    for start, stop in reversed(spans):
        group = min(32, stop - start)
        if a.numel() * (stop - start) <= _POOL_VOLUME_LIMIT:
            part = c[..., start:stop]
            factors = 1 - a * part
            grad = dy[..., start:stop]
            zero = factors == 0
            if cpu_shortcut and not bool(zero.any()):  # free(a)
                g = grad * (factors.prod(0) / factors)
            else:
                one = torch.ones_like(factors[:1])
                left = torch.cat((one, factors[:-1])).cumprod(0)
                right = torch.cat((one, factors[1:].flip(0))).cumprod(0).flip(0)
                # One flag per legacy group. Broadcast across its coordinates
                # instead of repeating the flag vector on the device.
                shape = (-1, group)
                groups = (stop - start) // group
                # Never let a saturated sibling change another order's VJP.
                if orders > 1:
                    saturated = zero.reshape(-1, orders, groups, group).any((0, 3))
                else:
                    saturated = zero.reshape(-1, groups, group).any((0, 2))
                exclusive = (left * right).unflatten(-1, shape)
                del left, right
                quotient = (factors.prod(0) / factors.masked_fill(zero, 1)).unflatten(-1, shape)
                g = grad * torch.where(saturated[..., None], exclusive, quotient).flatten(-2)
                del exclusive, quotient
            del factors, zero
            if stop - start == group:
                da.add_((g * part).sum(-1, keepdim=True))
            else:
                # Reassociation loses cancellation at fp32 and bf16. Consume
                # the at-most-four reduced vectors in reverse split order.
                partials = (g * part).unflatten(-1, (-1, group)).sum(-1)
                for contribution in reversed(partials.unbind(-1)):
                    da.add_(contribution.unsqueeze(-1))
                del partials
            if dc is not None:
                dc[..., start:stop] = (g * a).sum_to_size(part.shape)
            del g
            continue
        # Sub-tile large batches column-by-column inside each legacy 32-column
        # group so intermediates stay within ~4 MiB without changing group saturation.
        for g_start in reversed(range(start, stop, group)):
            g_stop = min(g_start + group, stop)
            sub = _pool_sub_tile(a, g_stop - g_start)
            sat = None
            for j0 in range(g_start, g_stop, sub):
                j1 = min(j0 + sub, g_stop)
                zero_j = (1 - a * c[..., j0:j1]) == 0
                if orders > 1:
                    s_j = zero_j.reshape(-1, orders, j1 - j0).any((0, 2))
                else:
                    s_j = zero_j.any()
                sat = s_j if sat is None else (sat | s_j)
            if orders > 1:
                sat = sat.unsqueeze(-1)
            fast_group = bool(cpu_shortcut and not bool(sat.any()))
            group_da = a.new_zeros(a.shape)
            for j0 in range(g_start, g_stop, sub):
                j1 = min(j0 + sub, g_stop)
                part_j = c[..., j0:j1]
                factors = 1 - a * part_j
                grad = dy[..., j0:j1]
                if fast_group:
                    g_j = grad * (factors.prod(0) / factors)
                else:
                    zero = factors == 0
                    one = torch.ones_like(factors[:1])
                    left = torch.cat((one, factors[:-1])).cumprod(0)
                    right = torch.cat((one, factors[1:].flip(0))).cumprod(0).flip(0)
                    exclusive = left * right
                    del left, right
                    quotient = factors.prod(0) / factors.masked_fill(zero, 1)
                    g_j = grad * torch.where(sat, exclusive, quotient)
                    del zero, exclusive, quotient
                del factors
                group_da.add_((g_j * part_j).sum(-1, keepdim=True))
                if dc is not None:
                    dc[..., j0:j1] = (g_j * a).sum_to_size(part_j.shape)
                del g_j
            da.add_(group_da)
            del group_da
    return da, dc


@_pool_field_grad.register_fake
def _grad_shapes(a, c, dy):
    return a.new_empty(a.shape), c.new_empty(c.shape)


def _save_field(ctx, inputs, output):
    a, c, ctx.orders = inputs
    ctx.save_for_backward(a, c)


def _backward_field(ctx, grad):
    if not ctx.needs_input_grad[1]:
        return _pool_activity_grad(*ctx.saved_tensors, grad, ctx.orders), None, None
    return (*_pool_field_grad(*ctx.saved_tensors, grad), None)


_pool_field.register_autograd(_backward_field, setup_context=_save_field)


class FieldPi(torch.nn.Module):
    """Π over one order's field. Rows are coordinate exponents.

    Structural membership stays row-addressed. Coordinate products are
    checkpointed separately by Layers.OrderFieldPi because equal fields
    need not have equal membership and the conversion is not invertible.
    """

    def __init__(self, exponents):
        super().__init__()
        if exponents.ndim != 2 or not exponents.is_floating_point():
            raise ValueError("expected floating [symbols, coordinates] exponents")
        self.field_exponents = torch.nn.Parameter(exponents.detach().clone())

    @staticmethod
    def field(codes, lanes, *, pool=None):
        """Pool shared or per-stream coordinates into [..., 2, width]."""
        if (codes.ndim not in (2, 3) or lanes.ndim < codes.ndim or lanes.size(-1) != 2
                or codes.shape[:-1] != lanes.shape[:codes.ndim-1]):
            raise ValueError("expected matching concept rows and two activity lanes")
        if not torch.is_grad_enabled() or (not codes.requires_grad and not lanes.requires_grad):
            if pool is not None:
                return pool(codes, lanes)
            coordinates = codes.to(lanes).clamp(0, 1).reshape(
                *codes.shape[:-1], *([1] * (lanes.ndim - codes.ndim + 1)), codes.size(-1))
            activity = lanes.clamp(0, 1).unsqueeze(-1)
            return _pool_field_nograd(activity, coordinates)
        coordinates = codes.to(lanes).clamp(0, 1).reshape(
            *codes.shape[:-1], *([1] * (lanes.ndim - codes.ndim + 1)), codes.size(-1))
        activity = lanes.clamp(0, 1).unsqueeze(-1)
        width = coordinates.size(-1)
        if width <= _pool_tile(activity) and activity.numel() * width <= 1 << 20:
            return 1 - (1 - activity * coordinates).prod(0)
        return _pool_field(activity, coordinates, 1)

    @staticmethod
    def order_fields(codes, lanes):
        """Pool two adjacent orders on the same frozen coordinates.

        The order axis immediately precedes the coordinate axis, so every
        product still reduces over seats. No extra code gradient is shared.
        """
        activity = torch.stack(lanes, -1).clamp(0, 1).unsqueeze(-1)
        coordinates = codes.to(activity).clamp(0, 1).reshape(
            *codes.shape[:-1], *([1] * (activity.ndim - codes.ndim)), codes.size(-1))
        return _pool_field(activity, coordinates, len(lanes)).unbind(-2)

    def forward(self, codes, lanes):
        return self.product(self.field(codes, lanes), self.field_exponents)

    @staticmethod
    def product(field, exponents):
        weights = exponents.to(field).clamp_min(0)
        log_field = field.clamp_min(torch.finfo(field.dtype).tiny).log()
        product = (log_field @ weights.T).exp()
        missing = (field == 0).to(field) @ (weights > 0).to(field).T
        valid = (missing == 0) & weights.any(dim=1)
        return torch.where(valid, product, 0).movedim(-1, 0)
