"""Basic-level occurrences and their promoted, fixed-capacity percept table."""
from dataclasses import dataclass, field, fields, replace

import torch
from torch import nn
from torch.nn import functional as F


#: The where wires, when wires, and state wires of an attended percept.
from architecture import POINT_WIRES, STATE_WIRES, WHERE_WIRES, WHEN_WIRES


def attended_capacity():
    """The rows of the table a look presents, ``attendedPercepts``."""
    from util import TheXMLConfig
    return int(TheXMLConfig.get('architecture.attendedPercepts', default=256))


def extent_members(spans, apertures):
    """Located parts within each aperture and wholes containing it, both [B, K, O]."""
    start, end = spans[:, None].unbind(-1)
    lo, hi = apertures.unbind(-1)
    lo, hi = lo[..., None], hi[..., None]
    live = (end > start) & (hi > lo)
    return live & (start >= lo) & (end <= hi), live & (start <= lo) & (end >= hi)


def form_geometry(basic, row, *, width_only=False):
    """Native extent and ordered constituents, shared by perception and expression."""
    root = basic.form_root(row)
    if root in getattr(basic.native, 'part_groups', {}):
        children, end = [], 0
        for leaf in basic._leaves()(root):
            element = basic._part_text(leaf)
            if element is None:
                raise ValueError('a spelling element has no character translation')
            children.append((element, end))
            end += len(element)
        return end, None, children
    raw = basic.form_of(row)
    if raw is not None:
        identity = getattr(basic.native, 'identity', None)
        children = () if identity is None else identity.nested.get(raw, ())
        if not children:
            return len(raw), raw, None
        return len(raw), None, tuple((part, lo) for part, lo, hi in children
                                     if part != raw and 0 <= lo < hi <= len(raw) and hi - lo == len(part))
    run = basic.runs.get(int(row))
    if run is None:
        texts = [basic._part_text(part) for part in basic.occurrences[int(row)][0]]
        if not texts or any(text is None for text in texts):
            return 0, None, None
        if width_only:
            # A traced opening only needs the extent. Avoid materializing
            # the host spelling (bytes.join is not a Dynamo operation).
            return sum(len(text) for text in texts), None, None
        # Added one by one: a traced opening cannot call ``bytes.join``.
        run = b''
        for text in texts:
            run = run + text
    return 0 if run is None else len(run), run, None


def occurrence_gate(events, expected, location, beta, *, two_way=False, return_focus=False):
    """Combine .what and .where at the same occurrence before any reduction."""
    from SensoryField import encounter
    prediction = expected[:, :, None].to(events)
    if location is not None:
        prediction = prediction * location[None].to(events)
    if two_way:
        from SensoryCortex import conjunction
        values = conjunction(events, prediction, beta)
    else:
        values = encounter(events, prediction, beta).experience
    return (values, prediction) if return_focus else values


def consume(bank, own, index, pushed):
    """Suppress competing covers of the selected interval, never a disjoint repeat."""
    # Keep the occurrence axis explicit. A pair of advanced indices plus
    # None relies on backend-specific indexing during native replay.
    at = index.clamp_min(0)[:, None]
    start, end = bank.span.unbind(-1)
    lo, hi = start.gather(1, at), end.gather(1, at)
    overlap = (start < hi) & (end > lo)
    taken = pushed & (index >= 0)
    own = torch.where(taken[:, None] & overlap, 0., own)
    same = bank.token == bank.token.gather(1, at)
    return own, taken & ~(same & (own > 0)).any(-1)


def fixation_aperture(bank, look, fixation):
    """Locate a fixation in the common occurrence table and select the extents it contains or lies in."""
    pages = torch.arange(len(fixation), device=fixation.device)
    row = fixation.clamp_min(0)
    span = bank.span[pages, row]
    live = (fixation >= 0) & (span[:, 1] > span[:, 0])
    where = torch.where(live[:, None], span, -1)[:, None]
    tick = torch.where(live, bank.time[pages, row], -1)
    when = torch.stack((tick, tick + (tick >= 0)), -1)[:, None]
    band = when_of(bank.table[pages, row], bank.width)[..., 0]
    band = torch.where(live[:, None], band, 0.)[:, None]
    inside, around = extent_members(look.span, where)
    scope = (inside | around) & look.filled[:, None]
    return where, when, band, scope, torch.where(scope[:, 0], 0, -1)


def scoped_max(values, scope):
    """Pool located values [R,B,O,2] over each aperture without an R×B×K×O allocation."""
    if scope.shape[1] == 0:
        return values[:, :, :0]
    # Keep the row-by-occurrence Pi table independent of the reading axis.
    # The extra zero is the initial value of the original scatter reduction,
    # including its share of the gradient when its lane ties at zero.
    if (torch.compiler.is_compiling()
            or values.shape[0] * values.shape[1] * scope.shape[1] * values.shape[2] <= 4_000_000):
        padded = F.pad(values, (0, 0, 0, 1))
        mask = F.pad(scope, (0, 1), value=True)
        return padded[:, :, None].masked_fill(~mask[None, ..., None], -torch.inf).amax(3)
    # Tile the reading axis and retain just the source and each mask.
    # amax otherwise saves a padded copy of every occurrence per word.
    def reduce_tile(source, mask):
        padded = F.pad(source, (0, 0, 0, 1))
        mask = F.pad(mask, (0, 1), value=True)
        return padded[:, :, None].masked_fill(~mask[None, ..., None], -torch.inf).amax(3)

    width = max(1, 4_000_000 // max(1, values.numel()))
    maxima = []
    for mask in scope.split(width, dim=1):
        if values.requires_grad and torch.is_grad_enabled():
            from torch.utils.checkpoint import checkpoint
            from HostReads import checkpoint_context
            reduced = checkpoint(reduce_tile, values, mask, use_reentrant=False,
                                 preserve_rng_state=False, context_fn=checkpoint_context)
        else:
            reduced = reduce_tile(values, mask)
        maxima.append(reduced)
    return torch.cat(maxima, dim=2)


def reading_scope(bank, width):
    """Occurrences in each reading's aperture, with each matching extent counted once."""
    scope = getattr(bank, 'scope', None)
    if scope is None:
        if getattr(bank, 'where', None) is None or getattr(bank, 'span', None) is None:
            slots = torch.arange(width, device=bank.token.device)
            return bank.token[:, None] == slots[None, :, None]
        inside, around = extent_members(bank.span, bank.where)
        scope = inside | around
    if width > scope.shape[1]:
        return F.pad(scope, (0, 0, 0, width - scope.shape[1]))
    return scope[:, :width]


@dataclass(frozen=True)
class PerceptBank:
    """The location-bound percepts of a sentence, made once by its one
    lookup and held on the device: every occurrence at every level of the
    percept tower (a part's event, a known form of several units, a whole's
    span, a reading's bracket), each as its muxed row (``table``: its code
    on one lane, then the where wires and the when wires, each wire ``c`` on
    the lanes ``c`` and ``1 - c``, :func:`muxed`), with its span, the
    reading that holds it and its time; and the code of each row of the
    first Pi the lookup names (``codes``). A text pump retires the muxed
    table after opening. Its indexed bank materializes only the selected
    occurrences under the sensoryCortex bound."""
    rows: tuple
    codes: torch.Tensor             # [rows, width] each row's code
    span: torch.Tensor              # [B, occurrences, 2]
    token: torch.Tensor             # [B, occurrences] the reading that holds it, or -1
    time: torch.Tensor              # [B, occurrences] the time of that reading
    table: torch.Tensor             # [B, occurrences, width + 2 (where + when)]
    activity: torch.Tensor          # [B, occurrences] its own activity
    where: torch.Tensor             # [B, readings, 2] each reading's bracket
    when: torch.Tensor              # [B, readings, 2] each reading's interval
    width: int = 0                  # the what columns of ``table``
    identity_width: int = 0         # the parts half of the what columns
    when_band: torch.Tensor = None       # [B, readings, 4]
    registry: object = None              # the where wires (``WhereRegistry``)
    surface_width: int = 0          # byte grid used to locate the observations
    # Of an image's bank, for each stream, each thing's occurrence and its
    # pixels' occurrences at their places within its box,
    # ``((occurrence, ((offset, pixel's occurrence), ...)), ...)``
    # (:meth:`BasicPercepts.with_things`). ``None``: the bank has none.
    things: tuple = None
    # Of an image's bank, each occurrence's intensity ``[B, occurrences]``
    # (nothing where none is; a thing's, the greatest of its pixels'), read
    # by the level of the alphabet it falls to (:meth:`BasicPercepts.fall`).
    # ``None``: a sentence's bank.
    values: torch.Tensor = None
    # Promoted rows of an attached image and where its occurrences/readings/rows
    # start in a unified sentence+image bank ``(O_text, K_text, R_text)``.
    image_rows: tuple = ()
    image_offset: tuple = None
    image_plan: object = field(default=None, repr=False, compare=False)
    # Set only by the text bank built from a single sentence clock.
    shared_instant: bool = field(default=False, init=False, repr=False, compare=False)
    stream_occurrences: int = field(default=0, init=False, repr=False, compare=False)
    # Derived from this table’s spans. Replacing its geometry starts a fresh scope.
    scope: torch.Tensor = field(default=None, init=False, repr=False, compare=False)
    part_support: torch.Tensor = field(default=None, init=False, repr=False, compare=False)
    # The indexed source and its materialized windows have disjoint
    # lifetimes. replace(bank, ...) deliberately drops derived reads.
    # A materialized window retains the source addresses for the reading
    # receipt even when token has been rebased to a sentence-local cursor.
    source_token: torch.Tensor = field(default=None, init=False, repr=False, compare=False)
    indexed: object = field(default=None, init=False, repr=False, compare=False)
    cortex: tuple = field(default=None, init=False, repr=False, compare=False)
    # Part, whole, live location factor, stored location factor.
    read_basis: tuple = field(default=None, init=False, repr=False, compare=False)
    place_axes: tuple = field(default=None, init=False, repr=False, compare=False)
    row_keys: tuple = field(default=(), init=False, repr=False, compare=False)
    row_ids: torch.Tensor = field(default=None, init=False, repr=False, compare=False)
    where_meta: tuple = field(default=None, init=False, repr=False, compare=False)
    response_width: int = field(default=0, init=False, repr=False, compare=False)
    native_width: torch.Tensor = field(default=None, init=False, repr=False, compare=False)
    rows_read_meta: tuple = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self):
        object.__setattr__(self, 'scope', None)
        object.__setattr__(self, 'read_basis', None)
        object.__setattr__(self, 'place_axes', None)
        object.__setattr__(self, 'row_keys', tuple(('bp', row) for row in self.rows))
        object.__setattr__(self, 'row_ids',
                           torch.tensor(self.rows, dtype=torch.long, device=self.table.device)
                           if self.rows else self.table.new_empty(0, dtype=torch.long))
        object.__setattr__(self, 'where_meta', None)
        object.__setattr__(self, 'rows_read_meta', None)

    def lookup_rows(self, rows, *, valid=None):
        """Read held percept codes for ``rows`` from this sentence bank (no fallback)."""
        from Meaning import require_sentence_tensor
        rows = torch.as_tensor(rows, device=self.codes.device, dtype=torch.long)
        valid = (torch.ones_like(rows, dtype=torch.bool) if valid is None
                 else valid.to(device=rows.device, dtype=torch.bool))
        if not self.rows:
            require_sentence_tensor(~valid.any(), 'missing basic percept in sentence bank')
            return self.codes.new_zeros(*rows.shape, self.width)
        names = self.row_ids.to(device=rows.device)
        codes_table = self.codes.to(device=rows.device)
        if len(self.rows) > 1 and any(a > b for a, b in zip(self.rows, self.rows[1:])):
            names, order = torch.sort(names)
            codes_table = codes_table.index_select(0, order)
        at = torch.searchsorted(names, rows.contiguous()).clamp_max(names.shape[0] - 1)
        require_sentence_tensor((~valid | (names[at] == rows)).all(), 'missing basic percept in sentence bank')
        return torch.where(valid[..., None], codes_table[at], 0.)

    @property
    def state(self):
        """The first lane of each muxed wire holds its evidence value."""
        if self.table is not None and self.table.ndim == 3 and has_state(self.table, self.width):
            return state_of(self.table, self.width)[..., 0]
        from FieldLogic import node_state
        return node_state(_observed(self.activity)) * (self.span[..., 1:] > self.span[..., :1])

    def _with_table(self, table, read_basis=None, *, tensor_rows=False):
        """Shallow copy updating ``table`` and ``read_basis`` without re-running
        ``__post_init__`` (avoiding ``len(self.rows)`` Dynamo guards)."""
        out = object.__new__(type(self))
        for name in _PERCEPT_BANK_FIELDS:
            if tensor_rows and name in ('rows', 'row_keys'):
                # Reading either Python tuple guards its exact length.
                # A prepared text look uses row_ids throughout, and its
                # eager caller restores the keys on the resulting field.
                object.__setattr__(out, name, self.row_ids if name == 'rows' else ())
                continue
            object.__setattr__(out, name, getattr(self, name))
        object.__setattr__(out, 'table', table)
        object.__setattr__(out, 'read_basis', read_basis)
        object.__setattr__(out, 'cortex', None)
        object.__setattr__(out, 'indexed', None)
        return out


_PERCEPT_BANK_FIELDS = tuple(f.name for f in fields(PerceptBank))


@dataclass(frozen=True)
class Attended:
    """A look's table: each attended percept's occurrence ``index`` ``[B,
    A]``, whether the row is filled, its muxed row (the where columns
    gathered from the where wires), its span, reading and time."""
    index: torch.Tensor
    filled: torch.Tensor
    table: torch.Tensor       # [B, A, width + 2 (where + when)]
    span: torch.Tensor        # [B, A, 2]
    token: torch.Tensor       # [B, A]
    time: torch.Tensor        # [B, A]


def muxed(what, wires):
    """A muxed row ``[..., width + 2 n]``: the what columns ``what``
    ``[..., width]`` on one lane, then each of the wires ``wires`` ``[...,
    n, 2]`` on its two lanes, wire by wire."""
    return torch.cat((what, wires.flatten(-2)), -1)


def what_of(table, width):
    """The what columns of a muxed row, ``[..., width]``."""
    return table[..., :width]


def wires_of(table, width):
    """The wires of a muxed row, each on its two lanes, ``[..., where +
    when, 2]``."""
    return table[..., width:].unflatten(-1, (-1, 2))


def where_of(table, width):
    """The where wires of a muxed row, ``[..., WHERE_WIRES, 2]``."""
    return wires_of(table, width)[..., :WHERE_WIRES, :]


def location_width(table, width):
    # .where is natively a 2-place [start, end] vector of width WHERE_WIRES.
    return WHERE_WIRES


def region_of(table, width):
    """Two occupied endpoints, each with its own independent evidence lanes."""
    return where_of(table, width)


def when_of(table, width):
    """The when wires of a muxed row, ``[..., WHEN_WIRES, 2]``."""
    start = location_width(table, width)
    return wires_of(table, width)[..., start:start + WHEN_WIRES, :]


def _observed(activity):
    # A silent occurrence supplies no evidence against itself.
    return torch.stack((activity, torch.zeros_like(activity)), -1)


def _sensory_wires(activity, attention, real):
    """Keep the OA pair separate from the two offered attention wires."""
    mask = real[..., None, None]
    if attention.shape[-2] == STATE_WIRES:
        return attention * mask
    if attention.shape[-2] != 2:
        raise ValueError('expected an attention pair or a four-place state')
    observed = _observed(activity.to(attention))
    return torch.cat((torch.stack((observed, 1 - observed), -1), attention), -2) * mask


def muxed_with_state(what, wires, state_wires):
    """Append the four-place ``.state`` channel on its two lanes after ``where`` and ``when``."""
    return torch.cat((muxed(what, wires), state_wires.flatten(-2)), -1)


def state_of(table, width):
    """Extract the four muxed evidence wires ``[..., STATE_WIRES, 2]``."""
    wires = wires_of(table, width)
    start = location_width(table, width) + WHEN_WIRES
    if wires.shape[-2] < start + STATE_WIRES:
        raise ValueError(
            f"table carries {wires.shape[-2]} wire pairs after width {width}; "
            f"expected at least {start + STATE_WIRES} for .state"
        )
    return wires[..., start:start + STATE_WIRES, :]


def has_state(table, width):
    """Whether ``table`` carries the four trailing ``.state`` wires."""
    return table.ndim >= 2 and table.size(-1) >= width + 2 * (location_width(table, width) + WHEN_WIRES + STATE_WIRES)


def stamp_bank_state(bank, state_pair, *, basic=None, for_read=False):
    """Stamp unsigned ``(for, against)`` ``state_pair`` ``[B, O, 2]`` onto ``bank.table``."""
    if state_pair is None or getattr(bank, 'table', None) is None or bank.table.shape[1] == 0:
        return bank
    table = bank.table
    real = (bank.span[..., 1] > bank.span[..., 0]).to(table)
    s = state_pair.to(table).clamp(0.0, 1.0)
    if s.ndim == 2:
        s = s[:, None, :].expand(-1, table.shape[1], -1)
    if s.shape[-1] != 2:
        raise ValueError('focused attention requires two evidence values')
    offered = torch.stack((s, 1. - s), -1) * real[..., None, None]
    had_state = has_state(table, bank.width)
    if had_state:
        observed = state_of(table, bank.width)[..., :2, :]
        s_lanes = torch.cat((observed, offered), -2)
    else:
        s_lanes = _sensory_wires(bank.activity, offered, real)
    prefix_cols = bank.width + 2 * (location_width(table, bank.width) + WHEN_WIRES)
    new_table = torch.cat((table[..., :prefix_cols], s_lanes.flatten(-2)), -1)
    if for_read and bank.cortex is not None:
        # A pump's .state changes on every descent. Only re-evaluate that factor.
        content, live, read = bank.cortex
        sf = field_factor(s_lanes, basic._state_entries(bank.row_ids, table))
        out = bank._with_table(new_table, tensor_rows=torch.compiler.is_compiling())
        object.__setattr__(out, 'cortex', (content, live * sf, read))
        return out
    new_basis = None
    if (basic is not None and bank.read_basis is not None and not had_state
            and getattr(basic, 'state_entries', None) is not None):
        row_ids = getattr(bank, 'row_ids', None)
        has_rows = (row_ids is not None and row_ids.shape[0] > 0) if torch.compiler.is_compiling() else bool(bank.rows)
        if has_rows:
            part, whole, live, stored = bank.read_basis
            rows_arg = row_ids if row_ids is not None else bank.rows
            sf = field_factor(state_of(new_table, bank.width), basic._state_entries(rows_arg, new_table))
            new_basis = (part, whole, live * sf, stored * sf)
    tensor_rows = (for_read and torch.compiler.is_compiling() and new_basis is not None
                   and bank.values is None and bank.image_offset is None
                   and bank.where_meta is not None
                   and (basic.full or not basic.conjunctions))
    return bank._with_table(new_table, read_basis=new_basis, tensor_rows=tensor_rows)


def attended(bank):
    """The table (:class:`Attended`) of every occurrence of ``bank``: a
    read of the bank reads them all, each at its own activity or at the
    share of a look's map."""
    span = bank.span
    B, O = bank.token.shape
    return table_of(bank, torch.arange(O, device=span.device)[None].expand(B, -1),
                    span[..., 1] > span[..., 0])


def table_of(bank, index, filled):
    """The table (:class:`Attended`) of the occurrences ``index`` ``[B, A]``
    of ``bank``, ``filled`` where a place holds one."""
    span = bank.span
    table = bank.table.gather(1, index[..., None].expand(-1, -1, bank.table.shape[2]))
    chosen = span.gather(1, index[..., None].expand(-1, -1, 2))
    if bank.registry is not None:
        wires = bank.registry.span_band(torch.where(filled[..., None], chosen, -1)).to(table)
        lanes = torch.stack((wires, 1 - wires), -1) * filled[..., None, None]
        table = muxed(what_of(table, bank.width),
                      torch.cat((lanes, wires_of(table, bank.width)[..., wires.shape[-1]:, :]), -2))
    token = torch.where(filled, bank.token.gather(1, index), -1)
    return Attended(index, filled, table, chosen, token, bank.time.gather(1, index))


def held_entries(entries):
    """Entries read at zero or above (:func:`Layers.weight_read`)."""
    from Layers import weight_read
    return weight_read(entries, 0.)


def held_within(entries):
    """Entries read within 0 to 1 (:func:`Layers.weight_read`)."""
    from Layers import weight_read
    return weight_read(entries, 0., 1.)


def attended_presence(gain, presence):
    """Scale a percept independently for the supporting and opposing piles."""
    return gain * presence


def lesser(a, b):
    """The lesser of ``a`` and ``b``; at a tie the derivative reaches both."""
    # The tie correction carries derivatives only. Avoid materializing
    # both full row-by-occurrence masks during local learning.
    if not torch.is_grad_enabled():
        return torch.minimum(a, b)
    return torch.where(a < b, a, b) + torch.where(a == b, a - a.detach(), 0.)


def field_factor(lanes, entries):
    """How far an attended percept holds a row's entries on one field (its
    where, or its when), by shared size: ``sum min(lane, entry) / sum
    entry`` over the wires' two lanes, ``[R, B, A]``, for ``lanes`` ``[B,
    A, wires, 2]`` and ``entries`` ``[R, wires, 2]`` (at zero or above). One
    where a row's entries sum to nothing."""
    # Bound the temporary row x occurrence product independently of how
    # many rows carry a place. The neutral row contributes no derivative.
    tile = max(1, (1 << 20) // max(1, lanes.numel()))
    def factor(rows):
        total = rows.sum((-1, -2))
        present = total > 0
        denominator = torch.where(present, total, 1.)[:, None, None]
        shared = lesser(lanes[None], rows[:, None, None]).sum((-1, -2))
        return torch.where(present[:, None, None], shared / denominator, 1.).to(lanes)
    # The compiled reduction fuses the wire comparison. Splitting the
    # row axis in Python specializes narrow to the first inventory size.
    if torch.compiler.is_compiling() and not torch.is_grad_enabled():
        return factor(entries)
    if entries.shape[0] <= tile:
        return factor(entries)
    return torch.cat([factor(rows) for rows in entries.split(tile)])


def place_factor_by_axis(lanes, entries):
    """:func:`field_factor` on the ``.where``, axis by axis (each axis its
    own wires), the place the product of the axes' results (sigma-pi
    §19.132): an axis on which every place agrees, as y and z do for text,
    reads one and leaves the others' discrimination as it is."""
    from architecture import AXIS_WIRES
    out = None
    for lo in range(0, lanes.shape[-2], AXIS_WIRES):
        f = field_factor(lanes[..., lo:lo + AXIS_WIRES, :], entries[..., lo:lo + AXIS_WIRES, :])
        out = f if out is None else out * f
    return out


def place_share_by_axis(lanes, entries):
    """The share of :func:`place_factor_by_axis`: each axis's
    :func:`field_share` times the other axes' factors, summed."""
    from architecture import AXIS_WIRES
    spans = range(0, lanes.shape[-2], AXIS_WIRES)
    factors = [field_factor(lanes[..., lo:lo + AXIS_WIRES, :], entries[..., lo:lo + AXIS_WIRES, :]) for lo in spans]
    out = 0
    for a, lo in enumerate(spans):
        others = 1
        for b, f in enumerate(factors):
            if b != a:
                others = others * f
        out = out + field_share(lanes[..., lo:lo + AXIS_WIRES, :], entries[..., lo:lo + AXIS_WIRES, :]) * others
    return out


def field_share(lanes, entries):
    """The derivative of :func:`field_factor` by each of the percept's lanes
    times the lane, summed, ``[R, B, A]``: ``sum lane . [lane <= entry] /
    sum entry``; nothing where a row's entries sum to nothing."""
    total = entries.sum((-1, -2))
    if torch.compiler.is_compiling() or entries.shape[0] * lanes.numel() <= 1 << 20:
        present = total > 0
        denominator = torch.where(present, total, 1.)[:, None, None]
        x = lanes[None]
        shared = (x * (x <= entries[:, None, None]).to(x)).sum((-1, -2))
        return torch.where(present[:, None, None], shared / denominator, 0.).to(lanes)
    out = lanes.new_zeros(entries.shape[0], *lanes.shape[:2])
    live = (total > 0).nonzero().flatten()
    if len(live):
        e = entries.index_select(0, live)
        x = lanes[None]
        held = (x <= e[:, None, None]).to(x)
        out = out.index_copy(0, live, (x * held).sum((-1, -2)) / total.index_select(0, live)[:, None, None])
    return out


def least_of_greater(x, c, chunk=1 << 24):
    """``min_k max(x[b, a, k], c[r, k])``, ``[R, B, A]``, for wires ``x``
    ``[B, A, K]`` and a constant ``c`` ``[R, K]``. The least is found
    without a gradient, a slab of rows at a time, and its value is then
    taken from ``x`` by index, so the gradient reaches ``x`` at the least
    wire alone and nothing ``[R, B, A, K]`` is kept for the backward."""
    B, A, K = x.shape
    R = c.shape[0]
    if not K:
        return x.new_ones(R, B, A)
    c = c.to(x)
    step = max(1, chunk // max(1, B * A * K))
    with torch.no_grad():
        held = x.detach()[None]
        least = torch.cat([torch.maximum(held, c[r:r + step, None, None, :]).argmin(-1)
                           for r in range(0, R, step)]) if R else x.new_zeros(0, B, A, dtype=torch.long)
    base = (torch.arange(B * A, device=x.device) * K).reshape(B, A)
    taken = x.reshape(-1)[base[None] + least]
    kept = c.gather(1, least.reshape(R, -1)).reshape(R, B, A)
    return torch.maximum(taken, kept)


def delivery_counts(surfaces):
    """Weight-independent adjacent byte counts, in delivery order."""
    from collections import Counter
    return [(raw, Counter(zip(raw, raw[1:])))
            for raw in (s.encode("utf-8", "surrogateescape") for s in surfaces)]


def delivery_capacity(surfaces, byte_rows, *, counts=None):
    """Count adjacent bytes in the existing delivery, before opening a packet.

    This is a size bound only. The native device lookup remains responsible
    for every match, including overlapping forms. No extents are staged.
    """
    if byte_rows is None:
        return None
    if counts is None:
        counts = delivery_counts(surfaces)
    reverse = {}
    for byte, row in enumerate(byte_rows):
        if row >= 0:
            if row in reverse:
                return None
            reverse[row] = byte
    return reverse, counts


class SlotCounts(list):
    """Counts for the full bank sum within lanes. Window counts stay separate."""
    def __init__(self, rows, slots):
        super().__init__(rows)
        self.sizes = tuple(map(len, slots))


def extra_capacity(delivery, patterns, candidates, *, extent=None):
    """Every additional interval has a two-byte prefix and a length.

    Count each (prefix, length) once even when a native run and a spelling
    nominate the same span. Masking can only remove non-NUL matches.
    """
    reverse, counts = delivery
    lengths = {}
    for form in candidates:
        if 0 in form:
            return None
        if len(form) > 1:
            lengths.setdefault((form[0], form[1]), set()).add(len(form))
    for run in patterns:
        # Element input consists exclusively of one native row per byte.
        if run[0] in reverse and run[1] in reverse:
            key = reverse[run[0]], reverse[run[1]]
            lengths.setdefault(key, set()).add(len(run))
    if extent is None:
        bounds = (sum(len(lengths.get(key, ())) * n for key, n in lane.items())
                  for _, lane in counts)
        if isinstance(counts, SlotCounts):
            return max(sum(next(bounds) for _ in range(n)) for n in counts.sizes)
        return max(bounds, default=0)
    # The first two bytes are necessary, never sufficient. A start i
    # of length n intersects a moving window [x,x+extent) exactly for
    # i-extent < x < i+n. Sweep this bound without decoding any matches.
    peak = 0
    for raw, _ in counts:
        events = [0] * (len(raw) + 1)
        for i, key in enumerate(zip(raw, raw[1:])):
            for size in lengths.get(key, ()):
                if i + size <= len(raw):
                    events[max(0, i - extent + 1)] += 1
                    events[i + size] -= 1
        active = 0
        for change in events:
            active += change
            peak = max(peak, active)
    return peak


def window_capacity(patterns, width, extent):
    """Bound runs touching the window, including those crossing either edge.

    A match of length at most L which intersects [a,b) is contained in
    [a-L+1,b+L-1). The backing bank still covers the entire delivery.
    """
    radius = max((len(p) - 1 for p in patterns if len(p) <= width), default=0)
    return run_capacity(patterns, min(width, extent + 2 * radius))


def run_capacity(patterns, width):
    """Bound overlapping matches without reading the surface.

    At a given start every matching pattern is a prefix of the longest
    one. Also, if no suffix can start a pattern until offset d, consecutive
    starts must be at least d apart. Both facts depend only on the inventory.
    """
    available = {p for p in patterns if 1 < len(p) <= width}
    if not available:
        return 0
    shortest = min(map(len, available))
    prefixes = {p[:end] for p in available for end in range(1, len(p) + 1)}
    simultaneous = max(sum(p[:i] in available for i in range(shortest, len(p) + 1))
                       for p in available)
    gap = shortest
    for p in available:
        if gap == 1:
            break
        for offset in range(1, gap):
            suffix = p[offset:]
            if suffix in prefixes or any(suffix[:i] in available for i in range(shortest, len(suffix))):
                gap = offset
                break
    return simultaneous * (1 + (width - shortest) // gap)


def merge_occurrences(own, context):
    """Deduplicate exact intervals in nomination order, independently in each stream."""
    spans = torch.cat((own, context), dim=1)
    if not spans.shape[1]:
        return spans, spans[..., 0].bool(), spans.new_zeros(len(spans))
    start, end = spans.unbind(-1)
    # Stable lexicographic order groups equal intervals, earliest nomination first.
    order = end.argsort(dim=1, stable=True)
    order = order.gather(1, start.gather(1, order).argsort(dim=1, stable=True))
    ordered = spans.gather(1, order[..., None].expand_as(spans))
    distinct = F.pad((ordered[:, 1:] != ordered[:, :-1]).any(-1), (1, 0), value=True)
    first = torch.zeros_like(distinct).scatter(1, order, distinct) & (end > start)
    order = (~first).int().argsort(dim=1, stable=True)
    live = first.gather(1, order)
    extents = spans.gather(1, order[..., None].expand_as(spans))
    return torch.where(live[..., None], extents, 0), live & (order < own.shape[1]), first.sum(1)


def spelling_occurrences(surface, spellings, groups, nominations, known, first_part):
    """Exact overlapping matches, the nominated extents and all known extent keys."""
    from FieldReverse import _window_hits
    batch, width = surface.shape
    empty = surface.new_empty(batch, 0)
    extent_keys, priorities, lengths = [], [], []
    matches = _window_hits(surface, torch.ones_like(surface, dtype=torch.bool), spellings, groups)
    for size, rows, match in matches:
        start = torch.arange(rows.shape[1], device=surface.device)
        key = start * (width + 1) + start + size
        extent_keys.append(torch.where(match & known[rows], key, -1))
        lengths.append(torch.full_like(rows, size))
        rank = nominations[rows]
        priorities.append(torch.where(match & (rank >= 0), rank * (width + 1) + start, -1))
    if not priorities:
        return empty.reshape(batch, 0, 2), empty.reshape(batch, 0, 2), empty
    priority = torch.cat(priorities, dim=1)
    keys = torch.cat(extent_keys, dim=1)
    # Match the form-major nomination order. A length/position has only one
    # exact spelling, even if several hashes collide.
    order = priority.argsort(dim=1, stable=True)
    sizes = torch.cat(lengths, 1)
    starts = priority.remainder(width + 1)
    spans = torch.where((priority >= 0)[..., None], torch.stack((starts, starts + sizes), -1), 0)
    spans = spans.gather(1, order[..., None].expand_as(spans))
    learned = priority.gather(1, order) >= first_part * (width + 1)
    return torch.where(learned[..., None], 0, spans), torch.where(learned[..., None], spans, 0), keys.sort(1).values


def part_starts(raw, spans, spellings):
    """First occurrence of each learned part within each span, or the surface width."""
    raw = raw.to(torch.uint8)
    batch, width = raw.shape
    lo, hi = spans.clamp(0, width).unbind(-1)
    starts = []
    for group in spellings:
        size = group.shape[1]
        if size > width:
            starts.append(lo.new_full((*lo.shape, len(group)), width))
            continue
        windows = raw.unfold(1, size, 1)
        count = windows.shape[1]
        pos = torch.arange(count, device=raw.device)
        step = max(1, (1 << 22) // max(1, batch * count * size))
        for keys in group.split(step):
            hit = (windows[:, :, None] == keys).all(-1).transpose(1, 2)
            # The nearest hit at or after each byte. A span may start anywhere,
            # including inside another hit, and a match must end inside it.
            positions = torch.where(hit, pos, width)
            following = positions.flip(-1).cummin(-1).values.flip(-1)
            following = F.pad(following, (0, 1), value=width)
            first = following.gather(2, lo.clamp_max(count)[:, None].expand(-1, len(keys), -1))
            first = first.transpose(1, 2)
            starts.append(torch.where(first + size <= hi[..., None], first, width))
    return torch.cat(starts, -1) if starts else lo.new_empty((*lo.shape, 0))


def escaped_part_starts(raw, spans, spellings):
    """First exact part in each interval, decoding truncated UTF-8 at its own boundaries."""
    batch, width = raw.shape
    if not width or not spans.shape[1] or not spellings:
        return spans.new_full((*spans.shape[:2], sum(map(len, spellings))), width)
    pos = torch.arange(width, device=raw.device)
    found = []
    # Only an inventory containing escaped bytes needs per-interval boundaries.
    # Chunk intervals and keys so a long learned inventory has bounded scratch.
    block = max(1, (1 << 16) // max(1, batch * width))
    for intervals in spans.split(block, dim=1):
        lo, hi = intervals.clamp(0, width).unbind(-1)
        remaining = torch.where(pos >= lo[..., None], hi[..., None] - pos, 0)
        surface = raw[:, None].expand_as(remaining).reshape(-1, width)
        cut = utf8_boundaries(surface, remaining.flatten(0, 1)).reshape(batch, -1, width + 1)
        starts = []
        for group in spellings:
            size = group.shape[1]
            if size > width:
                starts.append(lo.new_full((*lo.shape, len(group)), width))
                continue
            at = raw.unfold(1, size, 1)
            end = at.shape[1]
            eligible = (remaining[..., :end] >= size) & cut[..., :end] & cut[..., size:]
            chunk = max(1, (1 << 22) // max(1, batch * end * max(size, lo.shape[1])))
            for keys in group.split(chunk):
                matches = (at[:, :, None] == keys).all(-1)
                valid = eligible[..., None] & matches[:, None]
                starts.append(torch.where(valid, pos[:end, None], width).amin(-2))
        found.append(torch.cat(starts, -1))
    return torch.cat(found, 1)


def utf8_boundaries(raw, remaining, *, with_stride=False):
    """A cut through a multibyte character exposes each truncated byte as an element."""
    width = raw.shape[1]
    padded = F.pad(raw, (0, 3))
    first, second, third, fourth = (padded[:, n:n + width] for n in range(4))
    continuation = lambda byte: (byte >= 0x80) & (byte <= 0xBF)
    two = (first >= 0xC2) & (first <= 0xDF) & (remaining >= 2)
    three = ((first >= 0xE0) & (first <= 0xEF) & (remaining >= 3) & continuation(third)
             & ((first != 0xE0) | (second >= 0xA0)) & ((first != 0xED) | (second < 0xA0)))
    four = ((first >= 0xF0) & (first <= 0xF4) & (remaining >= 4)
            & continuation(third) & continuation(fourth)
            & ((first != 0xF0) | (second >= 0x90)) & ((first != 0xF4) | (second < 0x90)))
    interior = torch.zeros_like(raw, dtype=torch.bool)
    steps = tuple(starts & continuation(second) for starts in (two | three | four, three | four, four))
    for offset, step in enumerate(steps, start=1):
        interior |= F.pad(step, (offset, 0))[:, :width]
    cuts = F.pad(~interior, (0, 1), value=True)
    if with_stride:
        return cuts, 1 + steps[0].long() + steps[1] + steps[2]
    return cuts


def occurrence_parts(raw, spans, spellings, part_codes, catalog, *, escaped_elements=False, starts=None):
    """Join distinct located parts once, preserving the basis gradient at ties."""
    batch, occurrences = spans.shape[:2]
    if not spellings:
        return (part_codes.new_zeros(batch, occurrences, part_codes.shape[-1]),
                catalog.new_ones(batch, occurrences, catalog.shape[-1]))
    if starts is None:
        starts = (escaped_part_starts if escaped_elements else part_starts)(raw, spans, spellings)
    found = starts < raw.shape[1]
    coordinates = torch.cat((part_codes, catalog.to(part_codes)), -1)
    step = max(1, (1 << 22) // max(1, batch * coordinates.numel()))
    joined = []
    for mask in found.split(step, dim=1):
        joined.append(coordinates.masked_fill(~mask[..., None], -torch.inf).amax(-2))
    joined = torch.cat(joined, dim=1)
    parts, tight = joined.split((part_codes.shape[-1], catalog.shape[-1]), dim=-1)
    present = found.any(-1, keepdim=True)
    return torch.where(present, parts, 0.), torch.where(present, tight, 1.)


def held_at(bank, table, codes=None, *, occurrences=None):
    """Each row of ``bank`` at each attended percept of ``table`` ``[B, A,
    columns]`` (:func:`muxed`), read from the graded what columns by the least (each
    ``[rows, B, A]``): ``part``, the least of the percept's parts wires over
    the row's parts; ``whole``, the least, over the wires the row's wholes
    cut, of one less the percept's wholes wire. A row's own code is graded
    too: ``max(wire, 1 - code)`` stands for a part it holds to the degree
    ``code``. At codes of 0 and 1 these are the read of
    :meth:`BasicPercepts.read_points`. Nothing is read against a row (item
    1.4, §10.2)."""
    codes = bank.codes if codes is None else codes
    iw, width = bank.identity_width, bank.width
    point = what_of(table, width).to(codes)
    # Codes read from parts and wholes come detached (``bank_codes``); a
    # row's weights under ``basicFullMatrices`` keep their gradient.
    row = codes
    part = least_of_greater(point[..., :iw], 1 - row[:, :iw])
    support = getattr(bank, 'part_support', None)
    if support is not None and (occurrences is not None or table is bank.table):
        if occurrences is not None:
            support = support.gather(2, occurrences[None].expand(support.shape[0], -1, -1))
        part = part * support
    whole = least_of_greater(1 - point[..., iw:], row[:, iw:])
    return part, whole


def fold_boundaries(table, addresses, rows, lengths, *, whole):
    """Join parts or meet wholes, including repeated members in a row."""
    values = table[addresses]
    bounds = table.new_full((lengths.shape[0], table.shape[1]), float('inf') if whole else -float('inf'))
    bounds = bounds.scatter_reduce(0, rows[:, None].expand_as(values), values, 'amin' if whole else 'amax')
    return torch.where(lengths[:, None] > 0, bounds, 1. if whole else 0.)


class PlaceEntries(nn.Module):
    """The first Pi's learned entries. Each row's entries on the where wires
    and on the when wires of an attended percept: ``where_entries``
    ``[capacity, 2 * WHERE_WIRES]`` and ``when_entries`` ``[capacity, 2 *
    WHEN_WIRES]``, each the row's value on every wire's first lane (against
    the wire ``c``) and then on its second (against ``1 - c``). Learned and
    read at zero or above; a row whose entries on a field are all at nothing
    reads one at every place on it (the field is dropped). With
    ``what_width`` (``basicFullMatrices``), ``what_entries`` ``[capacity,
    what_width]``: each row's weights on every what column, the row's code
    and nothing beside it, begun at the code it was reserved with and moved
    by the gradient. With ``places`` (``basicFullMatrices``),
    ``field_entries`` ``[places, places]``: each where row's weights over
    the where field, a row a where seat and a column a place's seat
    (:meth:`BasicPercepts.read_where`). Each entry's beginning is kept
    (``*_begun``), the origin of the L1 term (``basicFullL1``)."""
    NAMES = ('where_entries', 'when_entries', 'state_entries', 'what_entries', 'field_entries')

    def __init__(self, capacity, what_width=0, places=0, state_wires=0):
        super().__init__()
        self.where_entries = nn.Parameter(torch.zeros(int(capacity), 2 * WHERE_WIRES))
        self.when_entries = nn.Parameter(torch.zeros(int(capacity), 2 * WHEN_WIRES))
        self.state_entries = (nn.Parameter(torch.zeros(int(capacity), 2 * int(state_wires)))
                              if state_wires else None)
        self.what_entries = (nn.Parameter(torch.zeros(int(capacity), int(what_width)))
                             if what_width else None)
        self.field_entries = (nn.Parameter(torch.zeros(int(places), int(places)))
                              if places else None)
        for name in self.NAMES:
            held = getattr(self, name)
            self.register_buffer(name.replace('entries', 'begun'),
                                 None if held is None else torch.zeros_like(held.detach()))
        # The ranges a step keeps them in under ``clampWeights`` ``project``.
        from Layers import bound_weights
        bound_weights(self.where_entries, 0.)
        bound_weights(self.when_entries, 0.)
        if self.state_entries is not None:
            bound_weights(self.state_entries, 0.)
        for held in (self.what_entries, self.field_entries):
            if held is not None:
                bound_weights(held, 0., 1.)

    def begin(self, name, row, value):
        """Row ``row`` of the entries ``name`` begun at ``value``."""
        with torch.no_grad():
            getattr(self, name)[row] = value.to(getattr(self, name))
            getattr(self, name.replace('entries', 'begun'))[row] = value.to(getattr(self, name))

    def distance(self, names=NAMES):
        """The sum of the absolute distance of the entries ``names`` from
        where each began."""
        return sum((getattr(self, name) - getattr(self, name.replace('entries', 'begun'))).abs().sum()
                   for name in names if getattr(self, name) is not None)

    def _load_from_state_dict(self, state, prefix, *args, **kwargs):
        # Stored parameters group positive wires first, then complements.
        # Old salience entries belong to FA. Leave OA unconstrained.
        for name in ('state_entries', 'state_begun'):
            old = state.get(prefix + name)
            if (self.state_entries is not None and self.state_entries.shape[1] == 2 * STATE_WIRES
                    and old is not None and old.ndim == 2 and old.shape[1] == 4):
                state[prefix + name] = F.pad(old.unflatten(1, (2, 2)), (2, 0)).flatten(1)
        for name in self.NAMES:
            if getattr(self, name) is not None:
                state.setdefault(prefix + name, getattr(self, name).detach().clone())
                begun = name.replace('entries', 'begun')
                state.setdefault(prefix + begun, getattr(self, begun).clone())
        super()._load_from_state_dict(state, prefix, *args, **kwargs)


class PlaceRows(nn.Module):
    """The immutable where of each nominated place in the first Pi: on each
    wire's two lanes, ``(plus, minus)``. A place keeps no what."""
    def __init__(self, capacity):
        super().__init__()
        self.seats = {}
        self.brackets = {}
        self.capacity = capacity
        # Preserve the binary32 observation through half-precision model casts.
        self.register_buffer('bits', torch.zeros(min(16, capacity), 2 * WHERE_WIRES,
                                                 dtype=torch.int32), persistent=False)

    def append(self, row, plus, minus):
        seat = len(self.seats)
        if seat >= len(self.bits):
            storage = self.bits.new_zeros((min(2 * seat, self.capacity), self.bits.shape[1]))
            storage[:seat].copy_(self.bits)
            self.bits = storage
        point = self.bits[seat].view(torch.float32)
        point[:WHERE_WIRES].copy_(plus)
        point[WHERE_WIRES:].copy_(minus)
        self.seats[row] = seat

    def __iter__(self):
        return iter(self.seats)

    def __len__(self):
        return len(self.seats)

    def __contains__(self, row):
        return row in self.seats

    def __getitem__(self, row):
        return tuple(self.bits[self.seats[row]].view(torch.float32).split((WHERE_WIRES, WHERE_WIRES)))

    def items(self):
        return ((row, self[row]) for row in self.seats)

    def values(self):
        return (self[row] for row in self.seats)


# The most first-sight runs held at once (no number of intensity levels).
EPHEMERAL_RUN_LIMIT = 256


class BasicPercepts(nn.Module):
    #: Entries of the first Pi allocated for each row, on average.
    ENTRIES_PER_ROW = 16
    #: The size of the keyed draw that raises a conjunction above its members.
    def __init__(self, native, identity_width, property_width, capacity, *,
                 parallel_state=None, parallel_state_width=None, open_state_attention=None):
        super().__init__()
        from OrderZero import SparsePositivePi
        self.capacity = int(capacity)
        if self.capacity < 1:
            raise ValueError('basicPerceptCapacity must be positive')
        self.identity_width, self.property_width = int(identity_width), int(property_width)
        self.width = self.identity_width + self.property_width
        object.__setattr__(self, 'native', native)
        object.__setattr__(self, 'whole', None)
        from util import TheXMLConfig
        self.parallel_state = (bool(TheXMLConfig.get('architecture.parallelState', default=False))
                               if parallel_state is None else bool(parallel_state))
        raw_state_width = (TheXMLConfig.get('architecture.parallelStateWidth', default=2)
                           if parallel_state_width is None else parallel_state_width)
        self.parallel_state_width = max(1, int(raw_state_width or 1))
        self.open_state_attention = (
            bool(TheXMLConfig.get('architecture.openStateAttention', default=True))
            if open_state_attention is None else bool(open_state_attention))
        # A percept's code is two lanes, each within 0 to 1 (:meth:`lanes`),
        # read from the codes of its parts and wholes whenever it is read: a
        # whole's code may change after the row is promoted, so no copy is
        # kept.
        self.register_buffer('promoted', torch.zeros(self.capacity, dtype=torch.bool))
        self.promoted_rows = set()
        self._observations = {}
        self.register_buffer('count', torch.zeros((), dtype=torch.long))
        # A reserved address can read its occurrence's own parts/wholes before
        # recurrence promotes it. Only declare/promote writes a durable row.
        self.occurrences = [None] * self.capacity
        self.index = {}
        self.words = {}
        self._word_row_index = None
        self.selectors = {}
        # The table of values: the value of each level of the alphabet met
        # (:meth:`level_seat`) and of each value beside the words
        # (:meth:`perceive_intensity`). A seat's code is its place among the
        # bins of the felt value (rule 55), the coarser image of its value.
        # Negative references below the fixed-axis namespace address it.
        self.register_buffer('value_codes', torch.zeros(self.capacity))
        self.register_buffer('value_count', torch.zeros((), dtype=torch.long))
        from util import TheXMLConfig
        # The alphabet of intensity: ``intensityPartCardinality`` levels on
        # the sorted line of values, evenly on 0..1. ``intensityLevelsFixed``
        # (the default) keeps them so; without it they are moved very slowly
        # by what falls to them (:meth:`learn`). Each level's
        # count of the intensities that fell to it, and the reference of its
        # seat in the table of values (0 until it is first met).
        cardinality = int(TheXMLConfig.get('architecture.intensityPartCardinality'))
        # Level ``k`` of ``n`` is ``k / (n - 1)`` exactly as a division gives it,
        # so that a pixel's step over its greatest step is its own level to
        # the last bit and is put back unchanged.
        self.register_buffer('levels', torch.arange(cardinality, dtype=torch.get_default_dtype())
                             / max(1, cardinality - 1))
        # Kept linear and fixed (``intensityLevelsFixed``): level ``k`` of ``n``
        # is ``k / (n - 1)`` for the life of the model, whatever falls to it,
        # so that a compiled run in bfloat16, which cannot hold a level's slow
        # drift, reads the same alphabet over 0..1 as an eager one.
        self.levels_fixed = bool(TheXMLConfig.get('architecture.intensityLevelsFixed'))
        self.LEVEL_RATE = float(TheXMLConfig.get('architecture.intensityLevelRate'))
        self.NEIGHBOUR_SHARE = float(TheXMLConfig.get('architecture.intensityNeighbourShare'))
        self.register_buffer('level_meets', torch.zeros(cardinality, dtype=torch.long))
        self.register_buffer('level_seats', torch.zeros(cardinality, dtype=torch.long))
        # The levels are the leaves of the whole space of values, as the
        # bytes are of the characters', and grouped by the one construction
        # (``PerceptProperties.leaf_groups``): the classes given before any
        # is learned are the runs of the alphabet in its order, as many as
        # the wholes half is wide, so each level's coordinate is its run's
        # and stays its own as the level moves (:meth:`value_whole`).
        from PerceptProperties import leaf_groups
        runs = max(1, min(self.property_width, cardinality))
        self.register_buffer('level_coordinate', torch.tensor(
            leaf_groups(((level * runs // cardinality,) for level in range(cardinality)), runs),
            dtype=torch.long), persistent=False)
        # The bins of the parts half and the coordinates of the wholes half
        # that one level gives together: a value's code agrees in its halves.
        agree = torch.zeros(max(1, self.identity_width), max(1, self.property_width), dtype=torch.bool)
        level = torch.arange(cardinality)
        agree[level * max(1, min(self.identity_width, cardinality)) // cardinality, self.level_coordinate] = True
        self.register_buffer('level_agree', agree, persistent=False)
        # The width in places of the Gaussian aperture about a part's centre
        # (``intensityPartSigma``): a part holds the places nearer its centre
        # than it, each weighed by the Gaussian; 0 sets no limit.
        self.part_sigma = int(TheXMLConfig.get('architecture.intensityPartSigma'))
        self.revision = 0
        # Each basic percept is a row of the first Pi over its parts and
        # wholes; the rows are written in the order the percepts are reserved.
        self.pi = SparsePositivePi(self.capacity, self.capacity * self.ENTRIES_PER_ROW)
        # The Pi of the value space, a sparse matrix of its own: row ``r`` is
        # row ``r`` of the table, and a value's row has its entries here, on
        # its part and its whole, a level of the alphabet (:meth:`value_keys`);
        # every other row is empty here, as a value's row is in the first Pi.
        self.value_pi = SparsePositivePi(self.capacity, 2 * self.capacity)
        # A conjunction of basic percepts is a row whose members are rows.
        self.conjunctions = {}
        # A thing's row: its pixels' rows, each at its place within the
        # thing's box, in their order there (:meth:`perceive_thing`).
        self.things = {}
        # The stored form each row of a form spells, and the rows of each
        # form; each row's key in ``index``.
        self._form_roots, self.form_rows, self._keys = {}, {}, {}
        # The run of characters of each row that spells no stored form and
        # whose parts are in order (:meth:`_run_of`).
        self.runs = {}
        # Bounded FIFO ring of first-sight unseen multi-byte runs created at end of brick,
        # kept separate from durable identity.word_rows / form_links / basic.form_rows.
        self._ephemeral_runs = {}
        self._ephemeral_cap = min(EPHEMERAL_RUN_LIMIT, max(32, self.capacity // 8))
        self._retired_ephemeral_rows = set()
        self._free_ephemeral_rows = []
        # A place's row: its kept where wires, on their two lanes
        # (:mod:`Places`); the cones met at each band.
        self.place_rows = PlaceRows(self.capacity)
        # Which rows are places': only theirs read and learn entries on the
        # where and the when wires (a row of the first Pi has one modality).
        self.register_buffer('place_mask', torch.zeros(self.capacity, dtype=torch.bool), persistent=False)
        self._place_cone_rows = {}
        # Store binary32 observations even when a model casts its parameters
        # to a lower precision. These live cones expire on restore.
        # Places are far fewer than percepts: their room is its own key, and
        # the host path grows it where more are met (place_cone_storage).
        place_cap = max(16, min(self.capacity, int(TheXMLConfig.get('architecture.placeCapacity', default=1024))))
        self.register_buffer('_place_cone_bits', torch.zeros(place_cap, 2 * WHERE_WIRES + self.width,
                             dtype=torch.int32), persistent=False)
        self.register_buffer('_place_cone_keys', torch.zeros(place_cap, WHERE_WIRES, dtype=torch.int64),
                             persistent=False)
        self.register_buffer('_place_cone_used', torch.zeros((), dtype=torch.int64), persistent=False)
        # Each row's kept value and weight on the where wires and on the when
        # wires of an attended percept. They are learned, so the module that
        # learns them registers them (``PartSpace.place_entries``); the
        # identity that holds this table keeps no parameter.
        # ``basicFullMatrices``: every row of the first Pi holds an entry on
        # every wire of its modality, the what columns included.
        self.full = bool(TheXMLConfig.get('architecture.basicFullMatrices'))
        # ``basicFullMatrices``: the where field is the reads of the place
        # rows, a column to each place's seat; a where row (a place's, or a
        # conjunction of places') has a seat and weights over every column.
        # Seats are ``place_cap`` in all, places and conjunctions together.
        self.where_seats = {}
        self.register_buffer('where_mask', torch.zeros(self.capacity, dtype=torch.bool), persistent=False)
        self.register_buffer('place_field', torch.zeros(place_cap if self.full else 0, dtype=torch.bool),
                             persistent=False)
        object.__setattr__(self, 'entries', PlaceEntries(
            self.capacity, self.width if self.full else 0, place_cap if self.full else 0,
            state_wires=STATE_WIRES if (self.parallel_state or self.open_state_attention) else 0))

    @property
    def where_entries(self):
        return self.entries.where_entries

    @property
    def when_entries(self):
        return self.entries.when_entries

    @property
    def state_entries(self):
        return self.entries.state_entries

    def part_codes(self, references, *, kind_hint=None):
        return self._boundary_codes(references, whole=False, kind_hint=kind_hint)

    def is_value(self, row):
        """Whether ``row`` is a basic percept of intensity, a pixel's row."""
        parts = self.occurrences[int(row)][0]
        return bool(parts) and min(parts) < -self.identity_width and int(row) not in self.things

    def whole_codes(self, references, *, kind_hint=None):
        return self._boundary_codes(references, whole=True, kind_hint=kind_hint)

    def value_bin(self, felt, width):
        """The bin of a felt value among ``width`` bins: the run, among
        ``width`` runs of the alphabet in its order, of the level the value
        falls to (:meth:`fall`). The parts half is cut by the levels, as the
        wholes half is (``level_coordinate``), so the bins follow the levels
        as they learn."""
        cardinality = len(self.levels)
        return self.fall(felt) * max(1, min(int(width), cardinality)) // cardinality

    def value_code(self, felt, width):
        """A value's code in the parts half, ``width`` wide (rule 55). A
        value is the segment from zero to itself, so a lesser value is a part
        of a greater: the catalog is the bins of the alphabet of intensity
        (:meth:`value_bin`), in order, each a part with one coordinate of its
        own, whatever the value's place, and the code is the OR of the bins
        at or below the value's level. The wholes half is
        :meth:`value_whole`, over the same levels."""
        bins = self.value_bin(felt, width).to(self.value_codes.device)
        return (torch.arange(width, device=self.value_codes.device) <= bins[..., None]).to(self.value_codes.dtype)

    def value_whole(self, felt):
        """A value's own whole in the wholes half: one at the coordinate of
        the group of the level it falls to (:meth:`fall`,
        ``level_coordinate``), as a character's is one at its group's. A
        range of values is the OR of the codes of the levels inside it, two
        ranges OR into the whole that holds the values of both and no
        others, and all the levels OR into the top. A whole ``r`` holds a
        value ``p`` when ``min_k max(1 - p_k, r_k)`` is one."""
        felt = torch.as_tensor(felt, device=self.value_codes.device)
        if not self.property_width:
            return self.value_codes.new_zeros(*felt.shape, 0)
        coordinate = self.level_coordinate[self.fall(felt)]
        return F.one_hot(coordinate, self.property_width).to(self.value_codes.dtype)

    def range_whole(self, low, high):
        """The whole over the levels of the alphabet from the level
        ``low`` falls to to the level ``high`` falls to, the OR of theirs.
        What it holds follows the levels as they learn, whatever the order
        of their coordinates."""
        index = torch.arange(len(self.levels), device=self.levels.device)
        inside = (index >= self.fall(low)) & (index <= self.fall(high))
        wholes = F.one_hot(self.level_coordinate, max(1, self.property_width))[:, :self.property_width]
        return (wholes * inside[:, None]).amax(0).to(self.value_codes.dtype)

    def segment_whole(self, felt):
        """A value as a whole over values: the segment from zero to itself,
        the OR of the levels from the first to the level it falls to. It
        holds every lesser value, as a lesser value is a part of it."""
        felt = torch.as_tensor(felt, device=self.value_codes.device)
        if not self.property_width:
            return self.value_codes.new_zeros(*felt.shape, 0)
        coordinate = self.level_coordinate[self.fall(felt)]
        return (torch.arange(self.property_width, device=coordinate.device)
                <= coordinate[..., None]).to(self.value_codes.dtype)

    def _value_rows(self, rows):
        """Which of ``rows`` are values' rows, and each one's felt value."""
        rows = [int(row) for row in torch.as_tensor(rows).flatten().tolist()]
        value = [0 <= row < len(self.index) and self.occurrences[row] is not None
                 and row not in self.place_rows and row not in self.conjunctions and self.is_value(row)
                 for row in rows]
        return value, [self.felt_of(self.occurrences[row][0][0]) if held else None
                       for row, held in zip(rows, value)]

    def _value_boundary(self, felt, *, whole):
        return self.value_whole(felt) if whole else self.value_code(felt, self.identity_width)

    def _value_count_host(self):
        buf = self.value_count
        cached = self.__dict__.get('_value_count_cache')
        can_cache = not torch.compiler.is_compiling() and not buf.is_inference()
        if can_cache and cached is not None and cached[0] is buf and cached[1] == buf._version:
            return cached[2]
        val = int(buf)
        if can_cache:
            self.__dict__['_value_count_cache'] = (buf, buf._version, val)
        return val

    def _boundary_codes(self, references, *, whole, kind_hint=None):
        ids = torch.as_tensor(references, device=self.value_codes.device, dtype=torch.long)
        width = self.property_width if whole else self.identity_width
        if not ids.numel():
            # An empty read must not make either code bank participate in backward.
            return self.value_codes.new_zeros(*ids.shape, width)
        if isinstance(references, (list, tuple)) and all(isinstance(ref, int) for ref in references):
            # The inventory already supplies the address namespace, including
            # mixed value/native reads. Do not ask the device to classify it.
            values = [i for i, ref in enumerate(references) if ref < -self.identity_width]
            if not values:
                return self._native_boundary_codes(ids, whole=whole)
            native = [i for i, ref in enumerate(references) if ref >= -self.identity_width]
            result = self.value_codes.new_zeros(*ids.shape, width)
            result[values] = self._value_boundary(self.felt_of(ids[values]), whole=whole)
            if native:
                result[native] = self._native_boundary_codes(ids[native], whole=whole)
            return result
        if kind_hint is not None:
            has_val, has_nat = kind_hint
            if not has_val and has_nat:
                return self._native_boundary_codes(ids, whole=whole)
            if has_val and not has_nat:
                return self._value_boundary(self.felt_of(ids), whole=whole)
        val_count = self._value_count_host()
        if not val_count and self._native_bank_ready(whole=whole):
            # All valid addresses when value_count == 0 are native (invalid value ids caught by check below if enabled).
            values = ids < -self.identity_width
            from Meaning import require_sentence_tensor
            require_sentence_tensor(~values.any(), 'unavailable value percept reference')
            return self._native_boundary_codes(ids, whole=whole)
        values = ids < -self.identity_width
        if val_count and self._native_bank_ready(whole=whole):
            safe_val_ids = torch.where(values, ids, -self.identity_width - 1)
            val_out = self._value_boundary(self.felt_of(safe_val_ids), whole=whole)
            nat_out = self._native_boundary_codes(torch.where(values, 0, ids), whole=whole)
            return torch.where(values[..., None], val_out, nat_out)
        result = self.value_codes.new_zeros(*ids.shape, width)
        if bool(values.any()):
            # A value is its own tightest part and its own whole: the bins at
            # or below it in the parts half, its level's group in the wholes.
            result[values] = self._value_boundary(self.felt_of(ids[values]), whole=whole)
        if bool((~values).any()):
            result[~values] = self._native_boundary_codes(ids[~values], whole=whole)
        return result

    def _native_bank_ready(self, *, whole):
        return (self.whole if whole else getattr(self.native, '_basis', None)) is not None

    def _native_boundary_codes(self, ids, *, whole):
        fallback = whole and self.whole is None
        bank = (self.native._basis if fallback else self.whole) if whole else self.native._basis
        native = bank.lookup_rows(ids)
        if whole:
            if native.shape[-1] >= self.width:
                half = native[..., self.identity_width:self.width]
            elif native.shape[-1] >= self.property_width:
                half = native[..., -self.property_width:]
            else:
                half = torch.nn.functional.pad(native, (0, self.property_width - native.shape[-1]))
            if fallback:
                half = half.clamp(0., 1.)
        else:
            half = native[..., :self.identity_width]
        return half.to(self.value_codes)

    def _identity(self):
        return getattr(self.native, 'identity', None) if self.native is not None else None

    def _part_text(self, part):
        """The characters a store row stands for in the part map: a part's
        run, a stored form, or the row's own bytes; ``None`` where it has
        none (no part map, or a row with no bytes)."""
        identity = self._identity()
        if identity is None or int(part) < 0:
            return None
        stamp = (len(identity.atoms), len(identity.word_rows))
        if self.__dict__.get('_text_stamp') != stamp:
            from WordIdentity import bytes_of
            texts = {row: bytes_of(atom[1]) for atom, row in identity.atoms.items()}
            texts.update({row: raw for raw, row in identity.word_rows.items()})
            self.__dict__['_texts'], self.__dict__['_text_stamp'] = texts, stamp
        held = self._texts.get(int(part))
        if held is not None:
            return held
        # A row's bytes are read once, when it is first read as a part, so
        # that its code does not move as the store grows.
        known = self.__dict__.setdefault('_raw_texts', {})
        if int(part) not in known:
            try:
                raw = self.native.bytes_for(int(part))
            except (IndexError, KeyError, AttributeError):
                raw = None
            known[int(part)] = bytes(raw) if raw and raw[:1] != identity.PREFIX[:1] else None
        return known[int(part)]

    def felt_of(self, references):
        """The value in the table of each value reference."""
        ids = torch.as_tensor(references, device=self.value_codes.device, dtype=torch.long)
        seats = -ids - self.identity_width - 1
        from Meaning import require_sentence_tensor
        require_sentence_tensor(((seats >= 0) & (seats < self._value_count_host())).all(),
                                'unavailable value percept reference')
        # Scalar tensor indexing asks Python for an integer under a scan
        # recorder. Keep both scalar and batched value reads on the device.
        return self.value_codes.index_select(0, seats.reshape(-1)).reshape(seats.shape)

    def felt(self, rows):
        """The way back: each value's row's centroid, the value of its part
        in the table of values: an atom's level of the alphabet, or the value
        beside the words. A code gives only its coarser image."""
        rows = torch.as_tensor(rows, dtype=torch.long)
        if not all(self.is_value(row) for row in rows.flatten().tolist()):
            raise ValueError('only a value percept has a felt value')
        parts = [self.occurrences[row][0][0] for row in rows.flatten().tolist()]
        return self.felt_of(parts).reshape(rows.shape) if parts else self.value_codes.new_zeros(rows.shape)

    def bin_of(self, codes):
        """The bin a value code cuts at, from its parts half: the last of its
        run of ones from the first bin. ``-1`` where the parts half is no such
        run, or where the wholes half is not the one coordinate of a level
        of that bin (the two halves are cut by the same levels)."""
        half = codes[..., :self.identity_width]
        count = half.eq(1).long().sum(-1)
        prefix = torch.arange(half.shape[-1], device=half.device) < count[..., None]
        valid = half.eq(prefix.to(half)).all(-1) & (count > 0)
        if self.property_width:
            whole = codes[..., self.identity_width:self.width]
            valid = valid & (whole.eq(1).long().sum(-1) == 1) & (whole.ne(0).long().sum(-1) == 1)
            agree = self.level_agree.to(codes.device)
            valid = valid & agree[(count - 1).clamp_min(0), whole.argmax(-1)]
        return torch.where(valid, count - 1, -1)

    def _felt_presence(self, value):
        value = torch.as_tensor(value, device=self.value_codes.device, dtype=self.value_codes.dtype)
        if value.ndim or not bool((value > 0) & (value <= 1)):
            raise ValueError('a value percept requires one felt presence in (0, 1]')
        return value

    def _seat(self, value):
        """The reference of ``value``'s seat in the table of values, written
        on first use."""
        known = (self.value_codes[:int(self.value_count)] == value).nonzero().flatten()
        return -self.identity_width - 1 - int(known[0]) if len(known) else self._new_seat(value)

    def _new_seat(self, value):
        """The reference of a new seat in the table of values holding ``value``."""
        seat = self._value_count_host()
        if seat == self.capacity:
            raise OverflowError('value percept capacity exhausted')
        self.value_codes[seat] = value
        self.value_count += 1
        if not torch.compiler.is_compiling() and not self.value_count.is_inference():
            self.__dict__['_value_count_cache'] = (self.value_count, self.value_count._version, seat + 1)
        return -self.identity_width - 1 - seat

    def fall(self, values):
        """The level of the alphabet each intensity of ``values`` falls to:
        the nearest of the levels (a value midway between two falls to the
        lesser)."""
        values = torch.as_tensor(values, device=self.levels.device).to(self.levels)
        return torch.bucketize(values.contiguous(), (self.levels[1:] + self.levels[:-1]) / 2)

    def adjacent_percepts(self, level):
        """Indices of the immediately smaller and larger admitted intensities.

        The endpoints bound the line even before either has a percept row.
        Inserting a level splits the link between its predecessor and successor.
        """
        last = len(self.levels) - 1
        admitted = (self.level_seats != 0).nonzero().flatten()
        lower = admitted[admitted < level]
        upper = admitted[admitted > level]
        neighbours = []
        if level > 0:
            neighbours.append(int(lower[-1]) if len(lower) else 0)
        if level < last:
            neighbours.append(int(upper[0]) if len(upper) else last)
        return neighbours

    @torch.no_grad()
    def learn(self, level, value, count=1):
        """The alphabet as a linear self-organizing map over 0 to 1 (Alec,
        2026-11-26: "each hit both moves its own vector and, to a lesser
        degree, those of its neighbors. And linked at fixed 0 and 1
        endpoints"; "they should change very slowly"), unless
        ``intensityLevelsFixed`` keeps it as it was made: ``count``
        intensities of mean ``value`` fell to ``level``. Each hit moves the
        level ``LEVEL_RATE`` of the way to it, and the level on each side
        ``NEIGHBOUR_SHARE`` of that. The first level stays at 0 and the last
        at 1, whatever falls to them or beside them. A neighbour moves no
        farther than the level hit, so the levels stay in order. A level's
        seat in the table of values, where it has one, moves with it."""
        if not count:
            return
        self.level_meets[level] += int(count)
        if self.levels_fixed:
            # The alphabet is linear and fixed: a hit is counted and moves nothing.
            return
        last = len(self.levels) - 1
        rate = 1 - (1 - self.LEVEL_RATE) ** int(count)
        target = torch.as_tensor(value).to(self.levels)
        neighbours = {level - 1, level + 1, *self.adjacent_percepts(level)}
        for at in (level, *sorted(neighbours)):
            if 0 < at < last:
                share = 1. if at == level else self.NEIGHBOUR_SHARE
                current = self.levels[at]
                low = torch.nextafter(self.levels[at - 1], current)
                high = torch.nextafter(self.levels[at + 1], current)
                self.levels[at] = torch.lerp(current, target, share * rate).clamp(low, high)
        seated = self.level_seats != 0
        self.value_codes[-self.level_seats[seated] - self.identity_width - 1] = self.levels[seated]

    def level_seat(self, level):
        """The reference of ``level``'s seat in the table of values, holding
        its value, written when the level is first met."""
        if not int(self.level_seats[level]):
            self.level_seats[level] = self._new_seat(self.levels[level])
        return int(self.level_seats[level])

    @torch.no_grad()
    def perceive_intensity(self, value, count=1):
        """An atom's basic percept: the level of the alphabet that ``value``
        falls to (:meth:`fall`), after ``count`` occurrences of it have moved
        the level (:meth:`learn`); the row over a part and a whole taken from
        the alphabet, the level's seat as its lower cut and as its upper cut,
        so that its region is the level and the set of values allowed to it
        is what falls to it. Its centroid is its level. The row is reserved,
        not promoted: its reader nominates it."""
        value = torch.as_tensor(value, device=self.levels.device, dtype=self.levels.dtype)
        if value.ndim or not bool((value >= 0) & (value <= 1)):
            raise ValueError('an intensity requires one value in [0, 1]')
        level = int(self.fall(value))
        self.learn(level, value, count)
        return self.atom(level)

    def atom(self, level):
        """The row of ``level``: its seat as its part and, where there is a
        property half, as its whole. The seat is the level's place on the
        line from 0 to 1, not an isolated letter: its part's code is the
        bins at or below it, so the row holds every lesser intensity as a
        part (:meth:`part`), and its whole is its level's group, which a
        collection joins into the segment between its members."""
        reference = self.level_seat(level)
        return self.reserve((reference,), (reference,) if self.property_width else ())

    def part(self, lesser, greater):
        """Whether the intensity of row ``lesser`` is a part of that of row
        ``greater`` (rule 55; Alec, 2026-12-27: ".3 is a part of .6"). An
        intensity is the segment from the anchor 0 to itself, so a lesser one
        is a part of a greater: its parts, the bins of the alphabet at or
        below its level (:meth:`value_code`), are among the greater's, and
        the segment it holds as a whole (:meth:`segment_whole`) lies inside
        the greater's. Zero is a part of every intensity and every intensity
        a part of 1. Two intensities of one bin are each a part of the other."""
        rows = [int(lesser), int(greater)]
        if not all(self.is_value(row) for row in rows):
            raise ValueError('part is read between two intensities')
        (a, b), (low, high) = (self.code(row)[:self.identity_width] for row in rows), self.felt(rows)
        return bool((a <= b).all()) and bool((self.segment_whole(low) <= self.segment_whole(high)).all())

    def perceive_intensities(self, values, observed=None):
        """Each observed intensity (by default each value above zero) perceived
        (:meth:`perceive_intensity`), with as many occurrences as it has: its
        row at each, ``-1`` where nothing is. Every intensity falls to its
        level before any level moves."""
        percepts = torch.full(values.shape, -1, dtype=torch.long, device=values.device)
        if observed is None:
            observed = values > 0
        found = [(value, observed & (values == value), int(self.fall(value)))
                 for value in values[observed].unique()]
        levels = sorted({level for _, _, level in found})
        # All simultaneous observations join the same ordered codebook
        # before any of their neighbours move.
        rows = {level: self.atom(level) for level in levels}
        for level in levels:
            here = [(value, int(mask.sum())) for value, mask, at in found if at == level]
            count = sum(n for _, n in here)
            self.learn(level, sum(float(value) * n for value, n in here) / count if len(here) > 1 else here[0][0], count)
        for value, here, level in found:
            percepts = torch.where(here, rows[level], percepts)
        return percepts

    @torch.no_grad()
    def perceive_thing(self, arrangement):
        """A thing's basic percept, as a form's is of its characters: its
        parts its pixels' basic percepts in their order within its box (row
        by row), each at its place relative to the box's origin
        (``arrangement``, ``((offset, pixel's row), ...)``), so that the same
        thing at another place is the same row; its whole the least upper cut
        all its pixels lie under, the property that holds at every one of its
        places. Its occurrence holds its pixels' parts, the lower cuts, in
        that order. The row is reserved, not promoted: its reader nominates
        it."""
        arrangement = tuple((tuple(map(int, offset)), int(pixel)) for offset, pixel in arrangement)
        parts = tuple(self.occurrences[pixel][0][0] for _, pixel in arrangement)
        wholes = ()
        if self.property_width:
            cuts = sorted({self.occurrences[pixel][1][0] for _, pixel in arrangement})
            wholes = (max(cuts, key=lambda cut: float(self.felt_of(cut))),)
        return self.reserve(parts, wholes, thing=arrangement)

    def collection_code(self, rows):
        """Common part and covering whole of the observed basic percepts. A
        collection of values is the range from its least to its greatest: its
        covering whole is the OR of the levels inside it
        (:meth:`range_whole`)."""
        codes = self.lookup_rows(rows)
        covering = codes[..., self.identity_width:].amax(0)
        value, felt = self._value_rows(rows)
        if value and all(value) and self.property_width:
            felt = torch.stack(felt)
            covering = self.range_whole(felt.amin(), felt.amax()).to(covering)
        return torch.cat((codes[..., :self.identity_width].amin(0), covering))

    def read_points(self, points, rows):
        """Read the two native boundaries of each basic percept separately,
        each 0 or 1 (rule 55): the point holds the percept's parts, and the
        percept's wholes hold the point. Nothing is read against a percept:
        a boundary that does not hold reads nothing. A value's row holds
        the point as the segment from zero to itself (:meth:`segment_whole`),
        so a collection of values, joined over its members, holds the values
        from its least to its greatest."""
        from IdentityRows import meet_ratios
        codes = self.lookup_rows(rows).to(points)
        lower = codes[:, :self.identity_width]
        upper = codes[:, self.identity_width:]
        value, felt = self._value_rows(rows)
        if any(value) and self.property_width:
            upper = torch.stack([self.segment_whole(felt[n]).to(points) if held else upper[n]
                                 for n, held in enumerate(value)])
        part, _ = meet_ratios(points[None, ..., :self.identity_width].clamp_min(0), lower[:, None, None])
        whole, _ = meet_ratios(upper[:, None, None],
            points[None, ..., self.identity_width:self.width].clamp_min(0))
        tolerance = 1e-6
        part, whole = (part >= 1 - tolerance).to(points), (whole >= 1 - tolerance).to(points)
        return torch.stack((torch.stack((part, torch.zeros_like(part)), -1),
                            torch.stack((whole, torch.zeros_like(whole)), -1)))

    @staticmethod
    def read_collection(boundaries, weights):
        """A collection generalizes its two boundaries, then requires both."""
        from FieldLogic import reduce
        # Each view offers a part and a whole. Join alternatives on each
        # boundary before meeting the boundaries, retaining both poles.
        alternatives = reduce(boundaries, operation='union', dim=1, weights=weights[None, :, None, None])
        return reduce(alternatives, operation='intersection', dim=0)

    def bind(self, whole):
        object.__setattr__(self, 'whole', whole)

    def dorsal(self, row):
        """A first-Pi conjunction inherits its members' single modality."""
        row = int(row)
        while row in self.conjunctions:
            row = self.conjunctions[row][0]
        return row in self.place_rows

    def one_modality(self, members):
        """Whether the rows ``members`` are all places' or all whats'."""
        return len({self.dorsal(m) for m in members}) <= 1

    def _where_seat(self, row):
        """A seat in the where field for the where row ``row``
        (``basicFullMatrices``)."""
        seat = len(self.where_seats)
        self.where_seats[int(row)] = seat
        self.where_mask[int(row)] = True
        return seat

    def _where_room(self):
        if self.full and len(self.where_seats) >= len(self.place_field):
            raise OverflowError('the where field has no room for another row')

    def reserve_conjunction(self, members):
        """A row of the first Pi whose members are basic percepts of one
        modality: what joins a what to a where is a concept's Sigma. Under
        ``basicFullMatrices`` a conjunction is a row of weights, begun at its
        members' (:meth:`reserve`): of whats, on the what columns; of
        places, over the where field. Otherwise it is read through its
        members by the sparse first Pi."""
        members = tuple(sorted(dict.fromkeys(map(int, members))))
        if len(members) < 2 or any(not 0 <= m < len(self.index) for m in members):
            raise ValueError('a conjunction joins two or more basic percepts')
        if not self.one_modality(members):
            raise ValueError('a conjunction joins basic percepts of one modality')
        parts = tuple(dict.fromkeys(part for m in members for part in self.occurrences[m][0]))
        wholes = set.intersection(*(set(self.occurrences[m][1]) for m in members))
        return self.reserve(parts, tuple(sorted(wholes)), members=members)

    def reserve(self, parts, wholes, *, word=None, members=None, thing=None):
        parts, wholes = tuple(map(int, parts)), tuple(dict.fromkeys(map(int, wholes)))
        # A conjunction is read through its members, so one over places'
        # rows, which have no parts, has none.
        if not parts and members is None:
            raise ValueError('a basic percept needs identity parts')
        key = (parts, wholes)
        if members is not None:
            key = ('conjunction', tuple(members))
        if thing is not None:
            # A thing is keyed by its pixels' rows at their places in its
            # box, as a form by its run of parts.
            key = ('thing', tuple(thing))
        row = self.index.get(key)
        if row is None:
            row = len(self.index)
            if row >= self.capacity:
                raise OverflowError('BasicPercepts capacity exhausted')
            where = members is not None and self.dorsal(members[0])
            if where:
                self._where_room()
            self.index[key] = row
            self._keys[row] = key
            self.occurrences[row] = parts, wholes
            if members is not None:
                self.conjunctions[row] = tuple(members)
            else:
                if thing is not None:
                    self.things[row] = tuple(thing)
                self.form_root(row)
            if self.pi.append(self.member_keys(row)) != row:
                raise RuntimeError('the first Pi disagrees with the basic percept rows')
            if self.value_pi.append(self.value_keys(row)) != row:
                raise RuntimeError('the Pi of the value space disagrees with the basic percept rows')
            if self.full and members is None:
                # The row's weights on the what columns begin at its code,
                # read on the wholes' codes as they stand now.
                if hasattr(self.whole, 'refresh_changed_property_codes'):
                    self.whole.refresh_changed_property_codes()
                self.entries.begin('what_entries', row, self.code(row).detach().clamp(0., 1.))
            elif self.full and where:
                # A conjunction of places begins with each member's weights
                # over the where field, the greatest of them: its read is
                # the product of its members' (:meth:`read_where`).
                held = self.field_weights(list(members)).detach()
                self.entries.begin('field_entries', self._where_seat(row), held.amax(0))
            # Non-place basic conjunctions are activation-only Pi (a * b) over
            # their members' activations, not Hadamard vector products (u * v).
            self.revision += 1
        if word is not None and self.words.get(int(word)) != row:
            self.words[int(word)] = row
            self._word_row_index = None
        return row

    def word_row_index(self, labels, device):
        """Sorted lexical names and their basic rows for this inventory."""
        from WordSurfaces import is_lexical_form
        cached = self._word_row_index
        if cached is None or cached[0] is not labels or cached[1].device != device:
            pairs = sorted((name, row) for name, row in self.words.items()
                           if labels is None or is_lexical_form(labels.get(name, '')))
            index = torch.tensor(pairs, dtype=torch.long, device=device).reshape(-1, 2).T.contiguous()
            self._word_row_index = labels, index
        return self._word_row_index[1].unbind(0)

    @property
    def place_cones(self):
        """The accumulated cones, keyed by the same place as MTM's count."""
        values = self._place_cone_bits.view(torch.float32)
        return {key: values[row].split((WHERE_WIRES, WHERE_WIRES, self.width))
                for key, row in self._place_cone_rows.items()}

    def place_cone_storage(self, needed):
        if needed > len(self._place_cone_bits):
            old = self._place_cone_bits
            cap = max(needed, 16, 2 * len(old))
            grown = old.new_zeros((cap, old.shape[1]))
            grown[:len(old)].copy_(old)
            self._place_cone_bits = grown
            old_keys = self._place_cone_keys
            grown_keys = old_keys.new_zeros((cap, old_keys.shape[1]))
            grown_keys[:len(old_keys)].copy_(old_keys)
            self._place_cone_keys = grown_keys
        return self._place_cone_bits.view(torch.float32)

    def reserve_place(self, plus, minus, *, key=None):
        """A row of the first Pi whose entries are on the where wires: on
        each wire's first lane ``plus`` (its least for lane over the
        occurrences met), on its second ``minus`` (the least of its against
        lane). It keeps no what."""
        plus = torch.as_tensor(plus, dtype=torch.float32).detach()
        minus = torch.as_tensor(minus, dtype=torch.float32, device=plus.device).detach()
        if key is None:
            from Places import definition_keys
            key, = definition_keys(plus[None], minus[None], None)
        row = self.index.get(key)
        if row is None:
            row = len(self.index)
            if row >= self.capacity:
                raise OverflowError('BasicPercepts capacity exhausted')
            self._where_room()
            self.index[key] = row
            self._keys[row] = key
            self.occurrences[row] = (), ()
            self.place_rows.append(row, plus, minus)
            self.place_mask[row] = True
            self._form_roots[row] = None
            if self.pi.append(self.member_keys(row)) != row or self.value_pi.append(()) != row:
                raise RuntimeError('the first Pi disagrees with the basic percept rows')
            # The place's where entries start at the cone's code: the least
            # of each wire's two lanes over the occurrences met. Its read is
            # the column of the where field at its seat; its weights over
            # the field begin on that column alone.
            self.entries.begin('where_entries', row, torch.cat((plus, minus)))
            if self.full:
                seat = self._where_seat(row)
                self.place_field[seat] = True
                self.entries.begin('field_entries', seat, F.one_hot(
                    torch.tensor(seat), len(self.place_field)).to(self.place_field.device))
            self.revision += 1
        return row

    def _held_entries(self, entries, index):
        """``entries`` at the rows ``index``, read at zero or above on a
        place's row and at nothing, with no gradient, on any other."""
        place = self.place_mask.to(index.device).index_select(0, index)[:, None]
        return torch.where(place, held_entries(entries.index_select(0, index)), 0.)

    def _entries(self, rows, like):
        """Each row's where and when entries, each ``[R, wires, 2]``, read at
        zero or above; nothing on a row that is not a place's."""
        index = (rows.to(device=self.where_entries.device, dtype=torch.long) if torch.is_tensor(rows)
                 else torch.as_tensor(list(rows), dtype=torch.long, device=self.where_entries.device))
        lanes = lambda e, n: self._held_entries(e, index).to(like).reshape(-1, 2, n).transpose(1, 2)
        return lanes(self.where_entries, WHERE_WIRES), lanes(self.when_entries, WHEN_WIRES)

    def _state_entries(self, rows, like):
        """Each row's ``.state`` entries ``[R, STATE_WIRES, 2]``, read at zero or above."""
        index = (rows.to(device=self.state_entries.device, dtype=torch.long) if torch.is_tensor(rows)
                 else torch.as_tensor(list(rows), dtype=torch.long, device=self.state_entries.device))
        return held_entries(self.state_entries.index_select(0, index)).to(like).reshape(
            -1, 2, STATE_WIRES).transpose(1, 2)

    def set_state_entry(self, row, state_value, state_encoding=None):
        """Bind basic percept ``row`` to modal ``state_value`` in ``[0, 1]`` on the first Pi."""
        if self.state_entries is None:
            raise RuntimeError('state_entries requires architecture.parallelState or architecture.openStateAttention')
        if state_encoding is None:
            from Spaces import StateEncoding
            state_encoding = StateEncoding()
        value = torch.as_tensor(state_value, device=self.state_entries.device, dtype=self.state_entries.dtype)
        code = state_encoding.encode(value).to(device=self.state_entries.device, dtype=self.state_entries.dtype)
        self.entries.begin('state_entries', int(row), F.pad(torch.stack((code, 1. - code)), (2, 0)).flatten())
        self.revision += 1

    def set_state_use_entry(self, row, sought, avoided):
        """Bind basic percept ``row`` to two-lane ``(for, against)`` pair in ``[0, 1]^2``."""
        if self.state_entries is None:
            raise RuntimeError('state_entries requires architecture.openStateAttention or architecture.parallelState')
        code = torch.tensor(
            [float(sought), float(avoided)],
            device=self.state_entries.device,
            dtype=self.state_entries.dtype,
        ).clamp(0.0, 1.0)
        self.entries.begin('state_entries', int(row), F.pad(torch.stack((code, 1. - code)), (2, 0)).flatten())
        self.revision += 1

    def place_factor(self, table, rows):
        """Each row's learned entries read at each attended percept of
        ``table`` ``[B, A, columns]`` (:func:`muxed`), ``[rows, B, A]``: the product of
        :func:`field_factor` on the where, on the when, and (when enabled) on the ``.state``.
        One at the place whose wires are the row's entries, falling as they differ, and one
        everywhere on a field whose entries are at nothing. The what is
        read by :func:`held_at`."""
        where, when = self._entries(rows, table)
        w, t = where_of(table, self.width), when_of(table, self.width)
        factor = place_factor_by_axis(w, where) * field_factor(t, when)
        if self.state_entries is not None and has_state(table, self.width):
            factor = factor * field_factor(state_of(table, self.width), self._state_entries(rows, table))
        return factor

    def state_share(self, table, rows):
        """Each row's share on the ``.state`` wires of each attended percept."""
        if self.state_entries is None or not has_state(table, self.width):
            return table.new_zeros(len(rows), *table.shape[:2])
        return field_share(state_of(table, self.width), self._state_entries(rows, table))

    def parthood(self, bank):
        """Each row's entries on the ``.where`` wires read at each occurrence
        of an image's bank by numerical parthood, ``[rows, B, O]``: one where
        the row's entries are less than or equal to the occurrence's wires on
        their two lanes, on every wire (a row with no entries there, a
        value's, at every place; a place's row whose cone is one place, at
        that place alone), and nothing elsewhere; times its entries on the
        ``.when`` and (when enabled) ``.state``, read as :meth:`place_factor` reads them."""
        rows, table = list(bank.rows), bank.table
        where, when = self._entries(rows, table)
        w, t = where_of(table, self.width), when_of(table, self.width)
        tolerance = 1e-6
        on_where = (w[None] >= where[:, None, None] - tolerance).flatten(-2).all(-1)
        factor = on_where.to(table) * field_factor(t, when)
        if self.state_entries is not None and has_state(table, self.width):
            factor = factor * field_factor(state_of(table, self.width), self._state_entries(rows, table))
        return factor

    def value_events(self, bank, *, unit=False):
        """Each row of an image's bank at each of its occurrences on two
        lanes, ``[rows, B, O, 2]``, read as a form is (:func:`held_at`): for
        where the occurrence holds the row's part and lies under its whole,
        nothing where it lies below the part, above the whole or where
        nothing is, and nothing against (item 1.4, §10.2); times the row's
        entries on the wires for its place (:meth:`parthood`). A value's row
        and an occurrence are compared by their values, the occurrence's the
        level it falls to (:meth:`levels_of`), by less-than-or-equal; their
        codes are the coarser image of it. A thing's row is read at a thing's
        occurrence alone, and any other row at a pixel's (:meth:`thing_events`)."""
        part, whole = held_at(bank, bank.table)
        rows = [int(row) for row in bank.rows]
        # A conjunction is read by its weights or through its members.
        value = [n for n, row in enumerate(rows) if self.is_value(row) and row not in self.conjunctions]
        if value:
            level = self.levels_of(bank).to(part)
            parts, wholes = zip(*(self.occurrences[rows[n]] for n in value))
            lower = self.felt_of([p[0] for p in parts]).to(part)
            # A row with no whole (no property half) lies under nothing.
            upper = torch.stack([self.felt_of(w[0]) if w else level.new_tensor(float('inf'))
                                 for w in wholes]).to(part)
            # An ignoto occurrence can only support what its bounds say.
            # The raw observation is kept for admission and reconstruction.
            known = bank.table[..., :self.identity_width].ne(0).any(-1)
            part[value] = torch.where(known, (level[None] >= lower[:, None, None]).to(part), part[value])
            whole[value] = torch.where(known, (level[None] <= upper[:, None, None]).to(part), whole[value])
        at = torch.ones_like(part) if unit else bank.activity[None].to(part) * self.parthood(bank)
        return self.thing_events(bank, torch.stack((part * whole * at, torch.zeros_like(at)), -1), at)

    def levels_of(self, bank):
        """The value of each occurrence of an image's bank ``[B, O]``: the
        level of the alphabet its intensity falls to."""
        return self.levels[self.fall(bank.values)]

    def thing_events(self, bank, events, at):
        """``events`` ``[rows, B, O, 2]`` of an image's bank with each
        thing's row read at each thing's occurrence as a form is, place by
        place: at each shift that lays the row's places on places of the
        occurrence, for where each place there holds the row's part at that
        place (numerical parthood, less-than-or-equal, element by element)
        and every one lies under the row's whole, and nothing against; the
        greatest over the shifts.
        So a run within a thing (a smaller thing's row) reads at it where it
        lies within it place by place. Each place is compared by its value,
        the level it falls to, and weighed by the Gaussian of the aperture
        (:meth:`weights`): a place of weight ``g`` that fails a test takes
        ``g`` from it. Times ``at`` ``[rows, B, O]``. A thing's
        row reads nothing at a pixel's occurrence, and any other row nothing
        at a thing's."""
        rows = [int(row) for row in bank.rows]
        mine = [n for n, row in enumerate(rows) if row in self.things]
        held = [(b, o, members) for b, found in enumerate(bank.things or ()) for o, members in found]
        if not mine and not held:
            return events
        pixel = events.new_ones(events.shape[1:3])
        if held:
            pixel[tuple(torch.tensor(i, device=pixel.device) for i in zip(*((b, o) for b, o, _ in held)))] = 0
        keep = torch.stack([pixel.new_zeros(()).expand_as(pixel) if n in mine else pixel for n in range(len(rows))])
        events = events * keep[..., None]
        if not mine or not held:
            return events
        point = self.levels_of(bank).to(events)                                         # [B, O]
        index, found = [], []
        for n in mine:
            arrangement = self.things[rows[n]]
            parts = self.felt_of(list(self.occurrences[rows[n]][0])).to(point)              # [P]
            wholes = self.occurrences[rows[n]][1]
            offsets = [offset for offset, _ in arrangement]
            weight = self.weights(offsets).to(point)
            upper = self.felt_of(list(wholes)).to(point) if wholes else None
            for b, o, members in held:
                there = dict(members)
                shifts = {tuple(e - d for e, d in zip(place, offsets[0])) for place in there}
                for offset in offsets[1:]:
                    shifts = {s for s in shifts if tuple(a + d for a, d in zip(s, offset)) in there}
                if not shifts:
                    continue
                # Every shift at once: the places of the occurrence under
                # the row's places, ``[shifts, places]``.
                under_row = torch.tensor([[there[tuple(a + d for a, d in zip(s, offset))] for offset in offsets]
                                          for s in sorted(shifts)], device=point.device)
                x = point[b][under_row]
                part = (1 - weight * (x < parts).to(x)).amin(1)
                under = (1 - weight * (x > upper).to(x)).amin(1) if wholes else torch.ones_like(part)
                index.append((n, b, o))
                found.append(torch.stack((part * under, torch.zeros_like(part)), 1).amax(0) * at[n, b, o])
        if found:
            n, b, o = (torch.tensor(i, device=events.device) for i in zip(*index))
            events = events.index_put((n, b, o), torch.stack(found).to(events))
        return events

    def kept_whats(self):
        """Decode just the what face of the active prefix for reconstruction."""
        count = len(self.index)
        what = self.bank_codes(range(count))
        place = self.place_mask[:count] | self.where_mask[:count]
        return torch.where(place.to(what.device)[:, None], 0., what)

    def kept_percept(self, rows):
        """The first Pi's way back (rule 79; §19.121, 1): for each row, the
        percept it keeps, ``(what, where, when)``: its code on the ``.what``,
        ``[R, width]`` (:meth:`bank_codes`; with ``basicFullMatrices`` its
        weights there, which the way up reads), and its
        entries on the ``.where`` and the ``.when`` wires, ``[R, wires, 2]``,
        each wire on its two lanes, read at zero or above as
        :meth:`place_factor` reads them. Matched against an occurrence of a
        sentence's field by shared size, these are the row's own read of
        that occurrence (:func:`held_at` and :meth:`place_factor`). A
        place's row recognises a place and gives back no ``.what``
        (§19.133)."""
        rows = list(rows)
        what = self.bank_codes(rows)
        place = torch.tensor([row in self.place_rows or row in self.where_seats for row in rows],
                             dtype=torch.bool, device=what.device)
        what = torch.where(place[:, None], 0., what)
        where, when = self._entries(rows, what)
        return what, where, when

    def what_weights(self, rows):
        """Each row's weights on the what columns ``[R, width]``
        (``basicFullMatrices``), read within 0 to 1: a what's row its
        entries, begun at its code (:meth:`reserve`); a conjunction of
        whats, its entries, begun at its members' weights; a where row (a
        place's, or a conjunction of places') no part and every whole, so
        that its read on the what is one everywhere, and no gradient."""
        index = torch.as_tensor(rows if torch.is_tensor(rows) else list(rows),
                                dtype=torch.long, device=self.where_entries.device)
        held = held_within(self.entries.what_entries.index_select(0, index))
        where = (self.place_mask | self.where_mask).to(index.device).index_select(0, index)[:, None]
        wholes = (torch.arange(self.width, device=index.device) >= self.identity_width).to(held)
        return torch.where(where, wholes, held)

    def field_weights(self, rows, *, indexed=False):
        """Each where row's weights over the where field ``[R, seats]``
        (``basicFullMatrices``), read within 0 to 1 and on the places'
        columns alone."""
        entries = self.entries.field_entries
        if indexed:
            index = rows.to(device=entries.device, dtype=torch.long)
        else:
            index = torch.tensor([self.where_seats[int(row)] for row in rows], dtype=torch.long,
                                 device=entries.device)
        held = held_within(entries.index_select(0, index))
        return held * self.place_field.to(held)

    def _where_columns(self, rows):
        """Of ``rows``, the positions of the where rows and of the places
        among them, and the places' seats, each a list."""
        where = [n for n, row in enumerate(rows) if int(row) in self.where_seats]
        places = [n for n in where if int(rows[n]) in self.place_rows]
        return where, places, [self.where_seats[int(rows[n])] for n in places]

    def _prepare_where_meta(self, rows, device):
        where, places, seats = self._where_columns(rows)
        if not where:
            return ()
        columns = (where, places, seats, [self.where_seats[int(rows[n])] for n in where])
        flat = torch.tensor([item for column in columns for item in column], device='cpu',
                            dtype=torch.long).to(device, non_blocking=True)
        return flat.split([len(column) for column in columns])

    def read_where(self, lanes, rows, *, where_meta=None):
        """``lanes`` ``[R, B, X, 2]`` of ``rows`` with each where row's
        replaced by its read over the where field (``basicFullMatrices``).
        The field is the places' own reads among ``lanes``, a column at each
        place's seat, nothing at a place not among them. A row's read is the
        weighted product over the field, ``prod_s (1 - w_s) + w_s f_s``, as
        a Pi reads its members: a weight of one takes the place's read, a
        weight of zero leaves the row as it is. A row over one place, begun
        on its own column alone, reads that place exactly; a row over two,
        the product of both."""
        if not self.full:
            return lanes
        if where_meta is not None:
            if not where_meta:
                return lanes
            where_t, places_t, seat, field_seats_t = where_meta
            device = lanes.device
            seat = seat.to(device)
            weights = self.field_weights(field_seats_t, indexed=True).to(lanes)
            held = torch.zeros(weights.shape[1], dtype=torch.bool, device=device).index_fill(0, seat, True)
            outside = torch.where(held, 1., 1 - weights).prod(-1)
            field = lanes.index_select(0, places_t.to(device))[..., 0]
            w = weights.index_select(1, seat).reshape(*weights.shape[:1], seat.shape[0], *([1] * (field.ndim - 1)))
            value = ((1 - w) + w * field[None]).prod(1) * outside.reshape(-1, *([1] * (field.ndim - 1)))
            return lanes.index_copy(0, where_t.to(device), torch.stack((value, torch.zeros_like(value)), -1))
        where, places, seats = self._where_columns(rows)
        if not where:
            return lanes
        device = lanes.device
        weights = self.field_weights([rows[n] for n in where]).to(lanes)           # [W, seats]
        seat = torch.tensor(seats, dtype=torch.long, device=device)
        held = torch.zeros(weights.shape[1], dtype=torch.bool, device=device).index_fill(0, seat, True)
        # A place outside ``lanes`` is not lit: its factor is ``1 - w``.
        outside = torch.where(held, 1., 1 - weights).prod(-1)                        # [W]
        field = lanes.index_select(0, torch.tensor(places, dtype=torch.long, device=device))[..., 0]
        w = weights.index_select(1, seat).reshape(*weights.shape[:1], len(seats), *([1] * (field.ndim - 1)))
        value = ((1 - w) + w * field[None]).prod(1) * outside.reshape(-1, *([1] * (field.ndim - 1)))
        return lanes.index_copy(0, torch.tensor(where, dtype=torch.long, device=device),
                                torch.stack((value, torch.zeros_like(value)), -1))

    def where_back(self, read, rows, *, where_meta=None):
        """``read`` ``[R, B, O]`` of ``rows`` with each where row's replaced
        by the way back of its weights over the where field
        (``basicFullMatrices``): the sum over the places among ``rows`` of
        its weight on each times that place's own ``read``."""
        if not self.full:
            return read
        if where_meta is not None:
            if not where_meta:
                return read
            where_t, places_t, seat, field_seats_t = where_meta
            device = read.device
            seat = seat.to(device)
            weights = self.field_weights(field_seats_t, indexed=True).to(read)
            own = read.index_select(0, places_t.to(device))
            # Under autocast the contraction is in the autocast dtype.
            back = torch.einsum('wp,pbo->wbo', weights.index_select(1, seat), own).to(read.dtype)
            return read.index_copy(0, where_t.to(device), back)
        where, places, seats = self._where_columns(rows)
        if not where:
            return read
        device = read.device
        weights = self.field_weights([rows[n] for n in where]).to(read)
        seat = torch.tensor(seats, dtype=torch.long, device=device)
        own = read.index_select(0, torch.tensor(places, dtype=torch.long, device=device))
        back = torch.einsum('wp,pbo->wbo', weights.index_select(1, seat), own).to(read.dtype)
        return read.index_copy(0, torch.tensor(where, dtype=torch.long, device=device), back)

    def place_code(self, rows, columns):
        """The coordinates appended to each row's what in the space of
        meanings, ``[rows, columns]``: its where entries' first lane, its
        when entries' first lane, then their second lanes, as many as
        ``columns`` holds (none where it holds none)."""
        index = torch.as_tensor(rows if torch.is_tensor(rows) else list(rows),
                                dtype=torch.long, device=self.where_entries.device)
        where = self._held_entries(self.where_entries.detach(), index)
        when = self._held_entries(self.when_entries.detach(), index)
        full = torch.cat((where[:, :WHERE_WIRES], when[:, :WHEN_WIRES],
                          where[:, WHERE_WIRES:], when[:, WHEN_WIRES:]), -1)
        if self.state_entries is not None:
            state = held_entries(self.state_entries.detach().index_select(0, index.to(self.state_entries.device)))
            full = torch.cat((full, state.to(full)), -1)
        columns = int(columns)
        if columns > full.shape[-1]:
            full = F.pad(full, (0, columns - full.shape[-1]))
        return full[:, :columns].to(self.value_codes)

    def carrying(self, tower, features):
        features = tuple(features if isinstance(features, (tuple, list)) else (int(features),))
        if tower == 'ps':
            # Part literals are ordered runs, including repeated parts.
            # Set containment would identify (a,b) with (b,a) and (a,a)
            # with (a), erasing precisely the information reverse needs.
            def contains(parts):
                return any(parts[start:start + len(features)] == features
                           for start in range(len(parts) - len(features) + 1))
            return tuple(row for row in self.index.values()
                         if contains(self.occurrences[row][0]))
        return tuple(row for row in self.index.values()
                     if set(features) <= set(self.occurrences[row][1]))

    def _tightest(self, parts):
        """The form's own tightest whole, from the catalog of its parts, or
        ``None`` where its parts are no form's of the catalog."""
        identity = getattr(self.native, 'identity', None)
        if identity is None or min(parts) < -self.identity_width:
            return None
        return identity.tightest(parts)

    def _run_tightest(self, run):
        """The tightest whole of a run of characters: the OR of the catalog
        codes of its parts, as an occurrence of the run reads it."""
        identity = self._identity()
        if not identity.property_width:
            return None
        atoms = identity.words.get(run) or identity.atoms_of(run)
        return torch.stack([identity.catalog_code(atom) for atom in atoms]).amax(0)

    def _stored_boundary_codes(self, references, *, whole, row):
        # Occurrence addresses already live in the host inventory. A value
        # reference reads the table of values. Native codes stay live.
        if min(references) < -self.identity_width:
            return self._boundary_codes(references, whole=whole)
        from RoundTensors import static_indices
        ids = static_indices(references, self.value_codes.device)
        return self._native_boundary_codes(ids, whole=whole)

    def subspace_bounds(self, row):
        """The parts half, the greatest of its parts' codes; the wholes half,
        the least of its wholes' codes: the class of all characters (all
        ones), the classes it lies in, and the form itself as its tightest
        whole."""
        parts, wholes = self.occurrences[int(row)]
        run = self.runs.get(int(row))
        if run is None:
            identity = self._stored_boundary_codes(parts, whole=False, row=row).amax(0)
        else:
            identity = self._identity().form(run).to(self.value_codes, non_blocking=True)
        if not self.property_width:
            return identity, identity.new_empty(0)
        if int(row) in self.things and wholes:
            # A thing is a whole over its pixels' values: the OR of their own
            # wholes, as a form's is the OR of its characters'.
            cuts = sorted({self.occurrences[pixel][1][0] for _, pixel in self.things[int(row)]})
            properties = self._stored_boundary_codes(cuts, whole=True, row=row).amax(0)
        elif wholes:
            if (self.whole is None
                    and getattr(self.native, '_basis', None) is None
                    and any(reference >= -self.identity_width for reference in wholes)):
                raise ValueError('basic percept property read requires its WholeSpace')
            properties = self._stored_boundary_codes(wholes, whole=True, row=row).amin(0)
        else:
            properties = identity.new_ones(self.property_width)
        tightest = self._tightest(parts) if run is None else self._run_tightest(run)
        if tightest is not None:
            properties = torch.minimum(properties, tightest.to(properties, non_blocking=True))
        return identity, properties

    def _bank_bounds(self, groups, *, whole):
        """Gather each occupied native address once for this set of row folds."""
        width = self.property_width if whole else self.identity_width
        references = sorted({ref for group in groups for ref in group})
        if not references or not width:
            return self.value_codes.new_ones(len(groups), width)
        bank = (self.whole if self.whole is not None else getattr(self.native, '_basis', None)) if whole else self.native._basis
        if bank is None:
            raise ValueError('basic percept property read requires its WholeSpace')
        position = {ref: i for i, ref in enumerate(references)}
        device = self.value_codes.device
        addresses = [position[ref] for group in groups for ref in group]
        rows = [i for i, group in enumerate(groups) for _ in group]
        lengths = list(map(len, groups))
        # The stored links already supply all four index columns. Stage them
        # together, with one device transfer per bank and no persistent copy.
        from RoundTensors import static_indices
        columns = static_indices(references + addresses + rows + lengths, device)
        refs, addresses, rows, lengths = columns.split((len(references), len(addresses), len(rows), len(lengths)))
        native = bank.lookup_rows(refs)
        table = native[:, self.identity_width:self.width] if whole else native[:, :width]
        if table.device != device or table.dtype != self.value_codes.dtype:
            table = table.to(self.value_codes, non_blocking=True)
        return fold_boundaries(table, addresses, rows, lengths, whole=whole)

    def _codes_for(self, rows):
        """Read ordinary stored rows together; keep the place-specific value charts."""
        ordinary, parts, wholes = [], [], []
        run_rows, runs, run_wholes = [], [], []
        codes = [None] * len(rows)
        for n, row in enumerate(rows):
            if not 0 <= row < len(self.index):
                raise ValueError('unavailable basic percept reference')
            members = self.occurrences[row]
            if members is None:
                codes[n] = self.code(row)
                continue
            p, w = members
            if (row in self.place_rows or row in self.conjunctions or row in self.things
                    or row in self._retired_ephemeral_rows
                    or min((*p, *w), default=0) < -self.identity_width):
                codes[n] = (self.value_codes.new_zeros(self.width)
                            if row in self._retired_ephemeral_rows else self.code(row))
            elif row in self.runs:
                run_rows.append(n)
                runs.append(self.runs[row])
                run_wholes.append(w)
            else:
                ordinary.append(n)
                parts.append(p)
                wholes.append(w)
        if ordinary:
            lower = self._bank_bounds(parts, whole=False)
            self._publish_bounds(codes, ordinary, lower, wholes, parts, self._tightest)
        if runs:
            identity = self._identity()
            lower = torch.stack([identity.form(run) for run in runs]).to(self.value_codes, non_blocking=True)
            self._publish_bounds(codes, run_rows, lower, run_wholes, runs, self._run_tightest)
        return codes

    def _publish_bounds(self, codes, positions, lower, wholes, groups, tightest):
        upper = self._bank_bounds(wholes, whole=True)
        if self.property_width:
            # Catalog bounds are host metadata. Transfer one bank at a time.
            bounds = [tightest(group) for group in groups]
            if any(bound is not None for bound in bounds):
                top = torch.full((self.property_width,), torch.inf, device='cpu')
                limits = torch.stack([top if b is None else b for b in bounds])
                upper = torch.minimum(upper, limits.to(upper, non_blocking=True))
        for n, code in zip(positions, torch.cat((lower, upper), 1).unbind(), strict=True):
            codes[n] = code

    def form_root(self, row):
        """Resolve a percept's native form once, retaining its address as the inventory grows."""
        row = int(row)
        identity = self._identity()
        if row in self._form_roots:
            root = self._form_roots[row]
            if isinstance(root, bytes):
                # Earlier checkpoints name forms by spelling. The native
                # vocabulary may be restored after this module's extra state.
                root = None if identity is None else identity.word_rows.get(root)
                if root is not None:
                    self._form_roots[row] = root
            return root
        root = None
        parts = self.occurrences[row][0]
        if row not in self.conjunctions and identity is not None and min(parts) >= -self.identity_width:
            try:
                root = identity.spelling_row(parts)
            except (IndexError, KeyError):
                pass
        self._form_roots[row] = root
        if root is not None:
            self.form_rows.setdefault(self.native.bytes_for(root), []).append(row)
        elif row not in self.conjunctions:
            self._run_of(row)
        return root

    def form_of(self, row):
        """Canonical bytes for APIs which inspect a named form."""
        root = self.form_root(row)
        if root is not None:
            return self.native.bytes_for(root)
        return self._form_roots[int(row)]  # None or a legacy name awaiting vocabulary restore

    @property
    def forms(self):
        return {row: self.form_of(row) for row in self._form_roots}

    def _run_of(self, row, *, admit_part=True):
        """A row of two or more parts in order that spells no stored form:
        the run of their characters is a part of its own in the part map
        (``WordIdentity.admit_part``) unless ephemeral, carried by every
        stored form and every occurrence that holds that run, so that the
        order of the parts is kept in the code."""
        identity = self._identity()
        parts = self.occurrences[row][0]
        if identity is None or len(parts) < 2 or min(parts) < -self.identity_width:
            return None
        texts = [self._part_text(part) for part in parts]
        if any(text is None for text in texts):
            return None
        from WordIdentity import text_of
        run = b''.join(texts)
        if len(text_of(run)) < 2:
            return None
        self.runs[row] = run
        from WordIdentity import base_atoms
        for atom in base_atoms(run):
            identity._atom(atom)
        if admit_part and text_of(run) not in identity.added:
            identity.admit_part(run)
        return run

    @torch.no_grad()
    def reserve_ephemeral_run(self, raw, part_ids, whole_ids):
        """Represent an unseen multi-byte form until promotion or FIFO eviction."""
        raw = bytes(raw)
        if len(raw) < 2:
            raise ValueError('ephemeral run requires at least two bytes')
        if raw in self.form_rows:
            self.retire_ephemeral_run(raw)
            return self.form_rows[raw][0]
        if raw in self._ephemeral_runs:
            row = self._ephemeral_runs.pop(raw)
            self._ephemeral_runs[raw] = row
            return row
        parts = tuple(map(int, part_ids))
        wholes = tuple(dict.fromkeys(map(int, whole_ids)))
        if not parts:
            raise ValueError('a basic percept needs identity parts')
        key = (parts, wholes)
        existing = self.index.get(key)
        if existing is not None:
            return existing
        row = None
        if self._free_ephemeral_rows:
            row = self._free_ephemeral_rows.pop(0)
            self._retired_ephemeral_rows.discard(row)
        elif len(self._ephemeral_runs) >= self._ephemeral_cap:
            old_raw = next(iter(self._ephemeral_runs))
            row = self._ephemeral_runs.pop(old_raw)
        if row is not None:
            old_key = self._keys.get(row)
            if old_key is not None and self.index.get(old_key) == row:
                del self.index[old_key]
            self.index.pop(('retired', row), None)
            self.runs.pop(row, None)
            self._form_roots.pop(row, None)
            self.index[key] = row
            self._keys[row] = key
            self.occurrences[row] = parts, wholes
            self._form_roots[row] = None
            self._run_of(row, admit_part=False)
            if self.full:
                if hasattr(self.whole, 'refresh_changed_property_codes'):
                    self.whole.refresh_changed_property_codes()
                self.entries.begin('what_entries', row, self.code(row).detach().clamp(0., 1.))
            self._ephemeral_runs[raw] = row
            self.revision += 1
            self._pi_stamp = None
            self._refresh_pi()
            return row
        if len(self.index) >= self.capacity:
            return None
        row = len(self.index)
        self.index[key] = row
        self._keys[row] = key
        self.occurrences[row] = parts, wholes
        self._form_roots[row] = None
        self._run_of(row, admit_part=False)
        if self.pi.append(self.member_keys(row)) != row:
            raise RuntimeError('the first Pi disagrees with the basic percept rows')
        if self.value_pi.append(self.value_keys(row)) != row:
            raise RuntimeError('the Pi of the value space disagrees with the basic percept rows')
        if self.full:
            if hasattr(self.whole, 'refresh_changed_property_codes'):
                self.whole.refresh_changed_property_codes()
            self.entries.begin('what_entries', row, self.code(row).detach().clamp(0., 1.))
        self._ephemeral_runs[raw] = row
        self.revision += 1
        return row

    @torch.no_grad()
    def retire_ephemeral_run(self, raw):
        """Retire an ephemeral run slot after durable promotion so it can be recycled."""
        raw = bytes(raw)
        row = self._ephemeral_runs.pop(raw, None)
        if row is None:
            return None
        self.runs.pop(row, None)
        old_key = self._keys.get(row)
        if old_key is not None and self.index.get(old_key) == row:
            del self.index[old_key]
        # Keep len(self.index) equal to the monotonic row count while freeing key.
        self.index[('retired', row)] = row
        self._keys[row] = ('retired', row)
        self._retired_ephemeral_rows.add(row)
        if row not in self._free_ephemeral_rows:
            self._free_ephemeral_rows.append(row)
        if self.full and self.entries.what_entries is not None:
            self.entries.begin('what_entries', row, torch.zeros_like(self.entries.what_entries[row].detach()))
        self.revision += 1
        self._pi_stamp = None
        self._refresh_pi()
        return row

    def _extend(self, row, parts):
        """A row of a form takes the parts its form has gained, after its
        own, under a key of its new parts."""
        old, wholes = self.occurrences[row]
        extra = tuple(part for part in map(int, parts) if part not in old)
        if not extra:
            return False
        new = old + extra
        self.occurrences[row] = new, wholes
        key = self._keys[row]
        key = (new, *key[1:])
        # The count of rows is the size of the index: an old key is given up
        # only for a new key that no other row holds.
        if key not in self.index:
            del self.index[self._keys[row]]
            self.index[key] = row
            self._keys[row] = key
        return True

    @torch.no_grad()
    def follow_forms(self, changed, new=None):
        """What follows a change of stored forms' codes (rule 61). Each row
        of a changed form takes the parts its form gained, in its occurrence
        and in the first Pi. Every promoted row of a changed form, of a form
        that a changed or ``new`` form holds as a run (its holders are among
        its nearest holders), and of a conjunction over one of them, has its
        code read again, as every code is read (:meth:`lanes`). Returns
        those promoted rows."""
        identity = getattr(self.native, 'identity', None)
        if identity is None:
            return []
        for row in range(len(self.index)):
            self.form_root(row)
        if not self.form_rows:
            return []
        changed = set(changed)
        touched = changed | ({bytes(new)} if new is not None else set())
        held = set().union(*(identity.inside.get(form, ()) for form in touched)) if touched else set()
        rows, extended = set(), False
        for form in sorted(changed | held):
            for row in self.form_rows.get(form, ()):
                if form in changed:
                    extended |= self._extend(row, identity.parts(form))
                rows.add(row)
        if not rows:
            return []
        for whole, members in self.conjunctions.items():
            if rows.intersection(members):
                rows.add(whole)
                rows.update(members)
        rows = [row for row in sorted(rows) if row in self.promoted_rows]
        if rows or extended:
            self.revision += 1
        if extended:
            self._refresh_pi()
        return rows

    def level_neighbours(self, row):
        """The rows of the levels beside a value's level. The alphabet of
        intensities is a linear map over 0 to 1: its levels stay in order
        (:meth:`learn`), so a level has at most two neighbours, the next
        below and the next above. Nothing for a row that is no level's."""
        row = int(row)
        if (row in self.place_rows or row in self.conjunctions or self.occurrences[row] is None
                or not self.is_value(row)):
            return []
        level = (self.level_seats == int(self.occurrences[row][0][0])).nonzero().flatten()
        if not len(level):
            return []
        found = []
        for beside in (int(level[0]) - 1, int(level[0]) + 1):
            if 0 <= beside < len(self.levels) and int(self.level_seats[beside]):
                reference = int(self.level_seats[beside])
                other = self.index.get(((reference,), (reference,) if self.property_width else ()))
                if other is not None and other != row:
                    found.append(int(other))
        return found

    def _root_forms(self):
        """Every row's form resolved, so that ``form_rows`` names them all."""
        for row in range(len(self.index)):
            if row not in self._form_roots and self.occurrences[row] is not None and row not in self.place_rows:
                self.form_root(row)

    def holder_rows(self, row):
        """The promoted rows whose finding can tell against ``row``'s
        concept (item 1.4, §12.1): the conjunctions over it (rule 53), the
        rows of the stored forms nearest to holding its form as a run (rule
        51), and, for a value, the levels beside its own
        (:meth:`level_neighbours`)."""
        row = int(row)
        found = [whole for whole, members in self.conjunctions.items() if row in members]
        found.extend(self.level_neighbours(row))
        self._root_forms()
        identity = self._identity()
        raw = None if row in self.conjunctions or row in self.place_rows or self.is_value(row) else self.form_of(row)
        if identity is not None and isinstance(raw, bytes):
            for holder in identity.nearest_holders(raw):
                found.extend(r for r in self.form_rows.get(bytes(holder), ()) if r != row)
        return [r for r in dict.fromkeys(found) if r in self.promoted_rows]

    def held_rows(self, row):
        """The promoted rows that ``row`` holds: its members where it is a
        conjunction, and the rows of the forms it is a nearest holder of."""
        row = int(row)
        if row in self.conjunctions:
            return [m for m in self.conjunctions[row] if m in self.promoted_rows]
        # Levels beside one another tell against each other, both ways.
        found = self.level_neighbours(row)
        self._root_forms()
        identity = self._identity()
        raw = None if row in self.place_rows or found else self.form_of(row)
        if identity is None or not isinstance(raw, bytes):
            return [r for r in found if r in self.promoted_rows]
        # A form's runs are a set: read in their byte order.
        for inside in sorted(identity.inside.get(raw, ())):
            if raw in identity.nearest_holders(inside):
                found.extend(r for r in self.form_rows.get(bytes(inside), ()) if r != row)
        return [r for r in dict.fromkeys(found) if r in self.promoted_rows]

    def _refresh_pi(self):
        """Write the first Pi again where a row's members changed: a form
        that gained a part has it in its row (:meth:`follow_forms`)."""
        if torch.compiler.is_compiling():
            return
        identity = getattr(self.native, 'identity', None)
        if identity is None:
            return
        layout_stamp = (
            len(identity.words), len(identity.added), len(identity.atoms),
            len(identity.word_rows), identity.revision, identity._layout(),
            getattr(self.whole, '_property_revision', None),
        )
        stamp = (*layout_stamp, len(self.index))
        if getattr(self, '_pi_stamp', None) == stamp:
            return
        self.pi.refresh_members([self.member_keys(row) for row in range(len(self.index))])
        if (self.full and self.entries.what_entries is not None
                and getattr(self, '_what_layout_stamp', None) != layout_stamp):
            with torch.no_grad():
                begun = self.entries.what_begun
                entries = self.entries.what_entries
                for row in range(len(self.index)):
                    if row in self.place_rows or row in self.conjunctions or row in self._retired_ephemeral_rows:
                        continue
                    new_code = self.code(row).detach().clamp(0., 1.).to(begun)
                    old_begun = begun[row]
                    if not torch.equal(new_code, old_begun):
                        delta = (new_code - old_begun).to(entries)
                        entries.data[row].add_(delta).clamp_(0., 1.)
                        old_begun.copy_(new_code)
            self._what_layout_stamp = layout_stamp
        self._pi_stamp = stamp

    def lanes(self, row):
        """A percept's two lanes, ``[2, width]``: for, and nothing against."""
        code = self.code(row)
        return torch.stack((code, torch.zeros_like(code)))

    def code(self, row):
        if not 0 <= int(row) < len(self.index):
            raise ValueError('unavailable basic percept reference')
        if int(row) in getattr(self, '_retired_ephemeral_rows', ()):
            return self.value_codes.new_zeros(self.width)
        if int(row) in self.place_rows:
            # A place has no part and no whole: it is read on the where wires.
            return self.value_codes.new_zeros(self.width)
        members = self.conjunctions.get(int(row))
        if members is not None:
            # Basic conjunctions combine scalar activations (a * b) via Pi,
            # leaving native .what vectors on their constituent percepts.
            vc = getattr(self, 'value_codes', None)
            if vc is not None:
                return vc.new_zeros(self.width)
            return torch.zeros_like(self.code(members[0])) if members else torch.zeros(getattr(self, 'width', 0))
        return torch.cat(self.subspace_bounds(int(row)))

    def observe(self, row, *, count=1):
        """The transient row is readable now. Publication waits for close."""
        row = int(row)
        if row not in self.promoted_rows:
            self._observations[row] = self._observations.get(row, 0) + count
        return row

    def sensory_rows(self):
        return self.promoted_rows.union(self._observations)

    def flush_observations(self):
        for row in self._observations:
            self.promote(row)
        self._observations.clear()

    @torch.no_grad()
    def promote(self, row, *, promoted=None):
        row = int(row)
        if row not in self.promoted_rows:
            self.promoted[row] = True
            self.promoted_rows.add(row)
            self.count += 1
            self.revision += 1
            if promoted is not None:
                promoted.add(row)
        return row

    def _leaves(self):
        ancestry = getattr(self.native, 'part_groups', {})
        def leaves(part, visiting=()):
            if part in visiting:
                raise ValueError('cyclic native part references')
            return tuple(leaf for child in ancestry[part]
                         for leaf in leaves(child, (*visiting, part))) if part in ancestry else (part,)
        return leaves

    def _expand_native_parts(self, ids, spans):
        """Expand recorded ancestry without reading occurrence addresses to Python."""
        from Meaning import require_sentence_tensor
        leaves = self._leaves()
        index, members = [], []
        widest = 1
        for part in range(len(self.native)):
            children = leaves(part)
            index.append((len(members), len(children)))
            offset = 0
            for child in children:
                length = len(self._part_text(child) or self.native.bytes_for(child))
                members.append((child, offset, length))
                offset += length
            index[-1] += (offset,)
            widest = max(widest, len(children))
        live = (ids >= 0) & (spans[..., 1] > spans[..., 0])
        require_sentence_tensor((~live | (ids < len(index))).all(),
                                'unavailable native part reference', IndexError)
        if not index or not ids.shape[1]:
            return ids[:, :0], spans[:, :0]
        # These columns come from the existing admitted ancestry, not from
        # observed tensor values. The occurrence walk and its size stay native.
        table = ids.new_tensor(index)
        records = ids.new_tensor(members + [(-1, 0, 0)])
        start, count, length = table[ids.clamp(0, len(index) - 1)].unbind(-1)
        require_sentence_tensor((~live | (length == spans[..., 1] - spans[..., 0])).all(),
                                'native part ancestry disagrees with its extent')
        count = torch.where(live, count, 0)
        end = count.cumsum(1)
        slots = torch.arange(ids.shape[1] * widest, device=ids.device).expand(len(ids), -1).contiguous()
        source = torch.searchsorted(end, slots, right=True).clamp_max(ids.shape[1] - 1)
        occupied = slots < end[:, -1:]
        within = slots - (end - count).gather(1, source)
        at = torch.where(occupied, start.gather(1, source) + within, len(members))
        row, offset, length = records[at].unbind(-1)
        lo = spans[..., 0].gather(1, source) + offset
        extents = torch.stack((lo, lo + length), -1)
        return row, torch.where(occupied[..., None], extents, 0)

    def member_keys(self, row):
        """The keys of a basic percept's members in the percept tower: its
        run of parts and each of its wholes. A value percept has none."""
        if int(row) in self._retired_ephemeral_rows:
            return []
        if int(row) in self.conjunctions:
            # Place conjunctions under ``basicFullMatrices`` use ``read_where``;
            # content conjunctions always combine member activations via Pi.
            if self.full and int(row) in self.place_rows:
                return []
            return [('bp', member) for member in self.conjunctions[int(row)]]
        if int(row) in self.place_rows:
            return []
        parts, wholes = self.occurrences[int(row)]
        if min(parts) < -self.identity_width:
            return []
        leaves = self._leaves()
        return [('ps', tuple(leaf for part in parts for leaf in leaves(part))),
                *(('ws', whole) for whole in wholes)]

    def value_keys(self, row):
        """A value's row's entries in the Pi of the value space: its part, a
        lower cut, and its whole, an upper cut, each a seat of the table of
        values (an atom's, its level's, :meth:`level_seat`). A thing's row's:
        its run of parts, its pixels' rows at their places, and its whole.
        Any other row has none there."""
        parts, wholes = self.occurrences[int(row)]
        if int(row) in self.things:
            return [('ps', self.things[int(row)]), *(('ws', whole) for whole in wholes)]
        if int(row) in self.conjunctions or int(row) in self.place_rows or not self.is_value(row):
            return []
        return [('ps', tuple(parts)), *(('ws', whole) for whole in wholes)]

    def read(self, percepts, brackets, rows, **options):
        """Tie both towers live, with the complementary pole from properties."""
        return self.read_bank(self.lookup(percepts, brackets, rows, **options))

    def _part_support(self, rows, identity, atoms, found):
        """The witnesses to the sparse Pi's individual native part memberships.

        A union of partial bit matches from different atoms can carry all the
        wires of a part that never occurred. The sparse Pi names its parts,
        so each member must have a witness within the same occurrence.
        """
        edges = []
        for index, row in enumerate(rows):
            if row not in self.conjunctions and row not in self.place_rows and row not in self._retired_ephemeral_rows:
                members = identity._row_atoms(self.occurrences[row][0])
                if members:
                    edges.extend((index, identity.atoms[member]) for member in members)
        if not edges or not len(atoms):
            return None
        targets, required = atoms.new_tensor(edges).unbind(1)
        names, permutation = atoms.sort()
        seats = torch.searchsorted(names, required.contiguous()).clamp_max(len(names) - 1)
        # An atom outside this occurrence alphabet may have a different
        # representation. Its graded wires remain its evidence.
        unrepresented = names[seats] != required
        seats = permutation[seats]
        supported = found.new_ones(len(rows), *found.shape[:2])
        step = max(1, (1 << 22) // max(1, found.shape[0] * found.shape[1]))
        for begin in range(0, len(edges), step):
            section = slice(begin, begin + step)
            present = found.index_select(-1, seats[section]) | unrepresented[section]
            present = present.permute(2, 0, 1)
            supported.scatter_reduce_(0, targets[section, None, None].expand_as(present),
                                      present, reduce='amin')
        return supported

    def _occurrence_what(self, percepts, spans, wholes, *, witness_rows=None):
        """Each occurrence's code ``[B, O, width]``, as a row's code is made
        (:meth:`subspace_bounds`). The parts half: the greatest of the codes
        of the identity atoms of the bytes it spans (of the part leaves it
        covers, where the store has no identity), each present to degree
        one. The wholes half: the least, over ``wholes``, of the greater of
        a whole's code and one less the degree it holds over the bytes
        spanned (its for lane, where it covers them all), and its tightest
        whole (all ones where none). Graded, with the gradient of each
        whole's degree."""
        from PerceptProperties import counts_in_spans
        part_ids, part_spans, primitive, raw, _ = percepts
        raw = raw[:, 0] if raw.ndim == 3 else raw
        device = raw.device
        B, O = spans.shape[:2]
        real = spans[..., 1] > spans[..., 0]
        codes = self.value_codes.new_zeros(B, O, self.width)
        held = codes.new_ones(B, O, self.property_width)
        identity = getattr(self.native, 'identity', None)
        bank = identity.occurrence_bank(device) if identity is not None and O else None
        support = None
        if bank is not None:
            spellings, rows, catalog, _ = bank
            basis = self.native._basis.lookup_rows(rows)[..., :self.identity_width]
            escaped = identity.escaped_elements(device)
            starts = (escaped_part_starts if escaped else part_starts)(raw, spans, spellings)
            if witness_rows is not None and not self.full:
                support = self._part_support(witness_rows, identity, rows, starts < raw.shape[1])
            parts, tight = occurrence_parts(raw, spans, spellings, basis, catalog,
                                            starts=starts)
            codes[..., :self.identity_width] = parts
            # A native alphabet can supply parts alone. In that layout the
            # receiving field's wholes start at one until a property cuts them.
            if self.property_width and catalog.shape[-1]:
                held = torch.minimum(held, tight)
        elif identity is not None and O:
            text = raw.tolist()
            coded, index = {}, []
            for b, row in enumerate(spans.tolist()):
                for a, z in row:
                    run = bytes(v & 0xff for v in text[b][a:z]) if z > a else None
                    if run not in coded:
                        coded[run] = len(coded)
                    index.append(coded[run])
            parts = self.value_codes.new_zeros(len(coded), self.identity_width)
            tight = self.value_codes.new_ones(len(coded), self.property_width)
            groups = []
            for run, n in coded.items():
                if run is None:
                    groups.append([])
                    continue
                atoms = identity.words.get(run) or identity.atoms_of(run)
                found = [identity.atoms[atom] for atom in atoms if atom in identity.atoms]
                groups.append(found)
                if found:
                    tightest = identity.tightest(found) if self.property_width else None
                    if tightest is not None:
                        tight[n] = tightest.to(tight)
            # One gather for all the sentence's runs, preserving each run's
            # exact max and its tie gradient. Padding must not join a zero tie.
            width = max(map(len, groups), default=0)
            if width:
                ids = torch.tensor([g + [-1] * (width - len(g)) for g in groups],
                                   dtype=torch.long, device=codes.device)
                values = self.part_codes(ids.clamp_min(0))
                parts = values.masked_fill((ids < 0)[..., None], -torch.inf).amax(1)
                parts = torch.where((ids >= 0).any(1)[:, None], parts, 0.)
            index = torch.tensor(index, dtype=torch.long, device=codes.device).reshape(B, O)
            codes[..., :self.identity_width] = parts[index]
            held = torch.minimum(held, tight[index])
        elif part_ids.shape[1] and O:
            leaves = part_ids.to(device)
            part = self.part_codes(leaves.clamp_min(0)).to(codes) * (leaves >= 0)[..., None]   # [B, P, iw]
            leaf_spans = part_spans.to(device)
            inside = ((leaf_spans[:, None, :, 0] >= spans[..., :1]) & (leaf_spans[:, None, :, 1] <= spans[..., 1:])
                      & (leaves >= 0)[:, None]).to(codes)                                     # [B, O, P]
            codes[..., :self.identity_width] = (inside[..., None] * part[:, None]).amax(2) if part.shape[1] else 0.
        if wholes and self.property_width and self.whole is not None and primitive is not None and O:
            # A whole held to the degree ``f`` (its for lane over the bytes
            # spanned, where it covers them all) bounds the wholes wires by
            # the greater of its code and ``1 - f``; nothing is cut.
            counts = counts_in_spans(raw, spans.to(device), observed=raw != 0)
            rows = torch.tensor(wholes, device=device)
            evidence = primitive.evidence_on_counts(counts, rows=rows)
            complete = real & (counts.sum(-1) == spans[..., 1] - spans[..., 0])
            degree = (evidence * complete[..., None, None]).to(codes)[..., 0]
            whole_codes = self.whole.lookup_rows(rows)[..., self.identity_width:self.width].to(codes)
            bound = least_of_greater(1 - degree, whole_codes.T).permute(1, 2, 0)             # [B, O, pw]
            held = torch.minimum(held, bound)
        codes[..., self.identity_width:] = held
        what = codes * real[..., None]
        return what if witness_rows is None else (what, support)

    def bank_codes(self, rows):
        """Each row's code ``[rows, width]``, read from the codes of its
        parts and wholes, once at the lookup of a sentence. A place's keeps
        no what: no parts and every whole, so that its read on the what is
        one everywhere. With ``basicFullMatrices`` the code is the row's
        weights (:meth:`what_weights`), with their gradient."""
        if self.full:
            if not len(rows):
                return self.value_codes.new_zeros(0, self.width)
            return self.what_weights(list(rows)).to(self.value_codes)
        result = self.value_codes.new_zeros(len(rows), self.width)
        ordinary = [row for row in rows if row not in self.place_rows and row not in self.conjunctions]
        kept = iter(self._codes_for(ordinary))
        for n, row in enumerate(rows):
            if row in self.place_rows:
                result[n, self.identity_width:] = 1.
            elif row in self.conjunctions:
                result[n] = self.code(row).detach().to(result)
            else:
                code = next(kept)
                result[n] = code.detach().to(result)
        return result.clamp(0., 1.)

    def _run_extents(self, part_ids, part_spans, keys, *, patterns=None):
        """Where each run of several parts among ``keys`` is found as an
        ordered, adjacent run of the part events: its span, for each
        stream."""
        identity = getattr(self.native, 'identity', None)
        atoms = (set(identity.atoms.values()) | set(identity.word_rows.values())) if identity is not None else set()
        valid = (part_ids >= 0) & (part_spans[..., 1] > part_spans[..., 0])
        starts, ends = [], []
        # A stored form's parts are a set; a row's run is in order.
        ordered = {tuple(self.occurrences[row][0]) for row in self.runs}
        for key in keys:
            run = key[1] if key[0] == 'ps' and isinstance(key[1], tuple) else ()
            count = part_ids.shape[1] - len(run) + 1
            if len(run) < 2 or count < 1 or (set(run) <= atoms and run not in ordered):
                continue
            if patterns is not None:
                patterns.append(run)
            match = valid[:, :count].clone()
            for offset, pid in enumerate(run):
                match &= valid[:, offset:offset + count] & (part_ids[:, offset:offset + count] == pid)
                if offset:
                    match &= part_spans[:, offset - 1:offset - 1 + count, 1] == part_spans[:, offset:offset + count, 0]
            starts.append(torch.where(match, part_spans[:, :count, 0], -1))
            ends.append(torch.where(match, part_spans[:, len(run) - 1:len(run) - 1 + count, 1], -1))
        if not starts:
            return part_spans[:, :0]
        return torch.stack((torch.cat(starts, 1), torch.cat(ends, 1)), -1)

    def _form_spans(self, part_ids, part_spans, keys):
        """Host inspection of the same native run extents used by the lookup."""
        spans = self._run_extents(part_ids, part_spans, keys)
        return [[tuple(span) for span in row if span[0] >= 0] for row in spans.tolist()]

    def _spelling_geometry(self, text, rows, identity, delivered):
        from FieldReverse import index_spellings
        # In the order of ``rows``: a form's rank orders the spans read.
        nominated = tuple(dict.fromkeys(
            form for form in ((self.form_of(row) or self.runs.get(row)) for row in rows
                              if row not in self.place_rows and row not in self.conjunctions
                              and row not in self._retired_ephemeral_rows)
            if form is not None and len(form) > 1))
        words = () if identity is None else identity.words
        # Learned multibyte parts may overlap and can be present at several
        # locations before the corresponding whole has a promoted Pi row.
        from WordIdentity import bytes_of
        learned = () if identity is None else tuple(bytes_of(run) for run in identity.added)
        candidates = tuple(dict.fromkeys((*nominated, *learned)))
        forms = tuple(dict.fromkeys((*candidates, *words)))
        if delivered is not None and all(b'\x00' not in form for form in forms):
            text = text[:, :delivered]
        forms = [form for form in forms if 0 < len(form) <= text.shape[1]]
        ranks = {form: i for i, form in enumerate(candidates)}
        surface = text.to(torch.uint8).long()
        _, spellings, groups = index_spellings(list(enumerate(forms)), text.device)
        known_forms = set(learned).union(words)
        from RoundTensors import static_indices
        metadata = [ranks.get(form, -1) for form in forms] + [int(form in known_forms) for form in forms]
        rank, membership = static_indices(metadata, text.device).view(2, len(forms)).unbind()
        known = membership.bool()
        spelled, learned, keys = spelling_occurrences(surface, spellings, groups, rank, known, len(nominated))
        return spelled, learned, keys, text.shape[1], candidates

    def lookup(self, percepts, brackets, rows, **options):
        """The one lookup of a sentence (:class:`PerceptBank`): its
        occurrences, each part's event, each known form of several units,
        each whole's span and each reading's bracket, each as its muxed row,
        and the codes of ``rows``. What a look reads of it is
        :meth:`read_bank` over a table of :func:`attended` ones."""
        rows = tuple(dict.fromkeys(map(int, rows)))
        # A nested native row retains its recorded part witnesses. Descend
        # those references, not its spelling or an alternative byte tiling.
        ancestry = getattr(self.native, 'part_groups', {})
        if ancestry and not options.get('element_input', False):
            ids, spans, primitive, raw, whole_spans = percepts
            ids, spans = self._expand_native_parts(ids, spans)
            percepts = ids, spans, primitive, raw, whole_spans
        ordered = {}
        def with_members(row, seen):
            for member in self.conjunctions.get(row, ()):
                with_members(member, seen)
            seen.setdefault(row, None)
            return seen
        for row in rows:
            with_members(row, ordered)
        rows = tuple(ordered)
        if not torch.compiler.is_compiling():
            self._refresh_pi()
        # The runs of several parts that the rows hold: where one is found,
        # it is an occurrence of its own.
        keys = tuple(dict.fromkeys(key for row in rows if row not in self.conjunctions
                                   for key in self.member_keys(row)))
        # The occurrences: each part's event, each known form of several
        # units where it is found, each whole's span, each reading's
        # bracket, once each in a stream.
        part_ids, part_spans, _primitive, raw, whole_spans = percepts
        device = (raw[:, 0] if raw.ndim == 3 else raw).device
        brackets = brackets.to(device)
        parts = part_spans.to(device)
        patterns = []
        runs = self._run_extents(part_ids.to(device), parts, keys, patterns=patterns)
        candidates = ()
        text = raw[:, 0] if raw.ndim == 3 else raw
        identity = getattr(self.native, 'identity', None)
        if not raw.is_floating_point():
            spelled, learned, known, width, candidates = self._spelling_geometry(
                text, rows, identity, options.get('delivered'))
        else:
            spelled = learned = parts[:, :0]
            known, width = None, text.shape[1]
        own = torch.cat((parts, runs, spelled), 1)
        context = torch.cat((brackets, learned) if whole_spans is None else
                            (whole_spans.to(device), brackets, learned), 1)
        spans, _own, counts = merge_occurrences(own, context)
        stream_occurrences = 0
        # The row metadata from the delivery bounds the device table.
        # Runs and spellings may cross a bracket. Reserve their separate
        # nominations for every window. Learned and spelled occurrences
        # are disjoint masks of the same list of length/position pairs.
        from BreakPacket import current
        bound = options.get('interval_capacity')
        plan = options.get('stream_plan')
        if not spans.numel():
            seats = limit = 0
        elif torch.compiler.is_compiling() or current() is not None:
            from Meaning import require_sentence_tensor
            seats, limit = spans.shape[1], text.shape[1]
            if options.get('element_input') and bound is not None:
                extras = (run_capacity(patterns, part_ids.shape[1]) +
                          run_capacity(candidates, width))
                delivery = options.get('delivery_capacity')
                if delivery is not None:
                    proposed = extra_capacity(delivery, patterns, candidates)
                    if proposed is not None:
                        extras = min(extras, proposed)
                seats = min(seats, max(1, bound + extras))
                if options.get('delivered') is not None:
                    limit = min(limit, options['delivered'])
                if plan is not None and plan.max_packed > 1 and getattr(plan, 'max_occurrences', 0):
                    extent = plan.max_occurrences
                    window_extras = (window_capacity(patterns, part_ids.shape[1], extent) +
                                     window_capacity(candidates, width, extent))
                    if delivery is not None and proposed is not None:
                        window_extras = min(window_extras,
                            extra_capacity(delivery, patterns, candidates, extent=extent))
                    stream_occurrences = min(seats, extent + min(extras, window_extras))
                require_sentence_tensor(spans[..., 1] <= limit, 'percept outside delivered bytes',
                                        OverflowError, streams=True)
            if options.get('shared_encoding'):
                # A spelling can nominate a seat at every byte even if it
                # never occurs. The shared encoder bounds actual occurrences
                # across the whole lane. The opening look uses a window,
                # but round selection still encodes the full lane.
                from LookNetwork import PERCEPT_SEATS
                width_per_seat = self.parallel_state_width if self.parallel_state else 1
                capacity = PERCEPT_SEATS // width_per_seat
                seats = min(seats, capacity)
                stream_occurrences = min(stream_occurrences or seats, seats)
            require_sentence_tensor(counts <= seats, 'percept interval capacity exceeded',
                                    OverflowError, streams=True)
        else:
            # Compact inspection and standalone reads preserve exact extents.
            ends = torch.where(spans[..., 0] < 0, text.shape[1], spans[..., 1])
            sizes = [counts.max(), ends.max()]
            if plan is not None and plan.max_packed > 1 and len(plan.starts) == len(spans):
                plan = plan.to(device)
                slots = torch.arange(brackets.shape[1], device=device)
                selected = (slots >= plan.starts[..., None]) & (slots < plan.ends[..., None])
                inside, around = extent_members(spans, brackets)
                hits = torch.bmm(selected.float(), (inside | around).float()) > 0
                sizes.append(hits.sum(-1).amax().clamp_min(1))
            seats, limit, *window = torch.stack(sizes).tolist()
            stream_occurrences = window[0] if window else 0
        spans = spans[:, :seats]
        if not spans.shape[1]:
            # A presentation with no text holds one empty occurrence, as a
            # row with no text does beside one that has some.
            spans = F.pad(spans, (0, 0, 0, 1))
        real = spans[..., 1] > spans[..., 0]
        holds, containing = extent_members(spans, brackets)
        token = (torch.where(holds.any(1), holds.int().argmax(1), -1) if holds.shape[1]
                 else torch.full_like(spans[..., 0], -1))
        when = options.get('when')
        when = torch.zeros_like(brackets) if when is None else when.to(device)
        time = (torch.where(token >= 0, when[..., 0].gather(1, token.clamp_min(0)), -1)
                if holds.shape[1] else token.clone())
        wholes = tuple(dict.fromkeys(whole for row in rows if row not in self.place_rows
                                     and row not in self.conjunctions for whole in self.occurrences[row][1]
                                     if whole >= -self.identity_width))
        # The occurrence fold reads only the bytes inside nominated
        # intervals. Preserve legacy negative slice semantics for unusual
        # external intervals, and leave the original source geometry intact.
        surface = raw[..., :limit]
        what, support = self._occurrence_what((part_ids, part_spans, _primitive, surface, whole_spans),
                                               spans, wholes, witness_rows=rows)
        dtype = options.get('dtype') or what.dtype
        registry, when_encoding = options.get('registry'), options.get('when_encoding')
        state_encoding = options.get('state_encoding')
        state_opt = options.get('state')
        parallel_state = bool(options.get('parallel_state', self.parallel_state))
        state_width = max(1, int(options.get('parallel_state_width', self.parallel_state_width)))
        place = torch.where(real, spans[..., 0], -1)
        wires = (registry.encode_span('text', torch.where(real[..., None], spans, -1)).detach().to(what) if registry is not None
                 else what.new_zeros(*place.shape, WHERE_WIRES))
        ticks = (when_encoding.encode(time.clamp_min(0)).to(what) * (time >= 0)[..., None]
                 if when_encoding is not None else what.new_zeros(*place.shape, WHEN_WIRES))
        lanes = lambda c: torch.stack((c, 1 - c), -1) * real[..., None, None]
        # An occurrence is present where every byte it spans is observed: a
        # missing byte supplies nothing to any row read there.
        text = raw[:, 0] if raw.ndim == 3 else raw
        seen = F.pad((text != 0).long().cumsum(-1), (1, 0))
        ends = spans.clamp(0, text.shape[-1])
        observed = (seen.gather(1, ends[..., 1]) - seen.gather(1, ends[..., 0])) == spans[..., 1] - spans[..., 0]
        if state_opt is None and not parallel_state:
            table = muxed(what * real[..., None], torch.cat((lanes(wires), lanes(ticks)), -2))
        else:
            from Spaces import StateEncoding, state_ordinates
            enc = StateEncoding() if state_encoding is None else state_encoding
            state_tensor = None if state_opt is None else torch.as_tensor(state_opt, device=what.device)
            if state_tensor is not None and state_tensor.ndim == 4 and state_tensor.shape[-2:] == (STATE_WIRES, 2):
                s_lanes = state_tensor.to(what) * real[..., None, None]
            elif state_tensor is not None and state_tensor.ndim == 2:
                s_wires = enc.encode(state_tensor.to(what)).to(what)
                s_lanes = lanes(s_wires)
            else:
                if state_tensor is not None and state_tensor.ndim == 3:
                    W_s = int(state_tensor.shape[2])
                    s_flat = state_tensor.reshape(spans.shape[0], -1).to(what)
                else:
                    ords = (state_ordinates(state_width, device=what.device, dtype=what.dtype)
                            if state_tensor is None else state_tensor.reshape(-1).to(device=what.device, dtype=what.dtype))
                    W_s = max(1, int(ords.shape[0]))
                    s_flat = None
                if W_s > 1:
                    spans = spans.repeat_interleave(W_s, dim=1)
                    real = real.repeat_interleave(W_s, dim=1)
                    token = token.repeat_interleave(W_s, dim=1)
                    time = time.repeat_interleave(W_s, dim=1)
                    what = what.repeat_interleave(W_s, dim=1)
                    wires = wires.repeat_interleave(W_s, dim=1)
                    ticks = ticks.repeat_interleave(W_s, dim=1)
                    observed = observed.repeat_interleave(W_s, dim=1)
                    holds = holds.repeat_interleave(W_s, dim=2)
                    containing = containing.repeat_interleave(W_s, dim=2)
                    if support is not None:
                        support = support.repeat_interleave(W_s, dim=2)
                if s_flat is not None:
                    s_wires = enc.encode(s_flat).to(what)
                elif real.shape[1] > 0:
                    s_wires = enc.encode(ords).to(what).repeat(real.shape[1] // W_s, 1)[None].expand(
                        spans.shape[0], -1, -1)
                else:
                    s_wires = what.new_empty(spans.shape[0], 0, 2)
                s_lanes = torch.stack((s_wires, 1 - s_wires), -1) * real[..., None, None]
            s_lanes = _sensory_wires(real & observed, s_lanes, real)
            table = muxed_with_state(what * real[..., None], torch.cat((lanes(wires), lanes(ticks)), -2), s_lanes)
        activity = (real & observed).to(dtype)
        when_band = None if when_encoding is None else when_encoding.encode(when[..., 0])
        bank = PerceptBank(rows, self.bank_codes(rows).to(device), spans, token, time, table.to(dtype),
                           activity, brackets.clone(), when.clone(), self.width, self.identity_width,
                           when_band, registry, surface_width=surface.shape[-1])
        if stream_occurrences:
            repeats = spans.shape[1] // max(1, seats)
            object.__setattr__(bank, 'stream_occurrences', stream_occurrences * repeats)
        object.__setattr__(bank, 'shared_instant', options.get('shared_instant', False))
        object.__setattr__(bank, 'scope', holds | containing)
        object.__setattr__(bank, 'part_support', support)
        return bank

    def prepare(self, bank):
        """Read the fixed opening once for all looks and candidate paths.

        Only geometry and the Pi's local read are shared. Activity, requests,
        conjunctions and forecasts are evaluated on each path's own history.
        The bank expires at the sentence boundary before another update.
        """
        if bank.rows:
            stored = self.place_factor(bank.table, bank.rows)
            # The bank stores detached location wires. An attended read
            # reconnects those wires to the registry; salience deliberately
            # reads the stored ones. Share each graph only with its own readers.
            fixed_grid = (not torch.is_grad_enabled() and bank.shared_instant
                          and bank.registry is not None and bank.registry._ranges['text'][0] == 0)
            live = (stored if bank.registry is None or fixed_grid else self.place_factor(
                attended(bank).table, bank.rows))
            basis = (*held_at(bank, bank.table), live, stored)
            object.__setattr__(bank, 'read_basis', basis)
            object.__setattr__(bank, 'where_meta', self._prepare_where_meta(bank.rows, bank.table.device))
            through = not getattr(self, 'full', False)
            places = getattr(self, 'place_rows', ())
            keep_mask = (torch.tensor([row not in self.conjunctions for row in bank.rows],
                                      dtype=torch.bool, device='cpu').to(bank.table.device, non_blocking=True)
                         if through else None)
            place_idx = [n for n, row in enumerate(bank.rows) if row in places]
            place_t = place_rows = None
            if place_idx:
                place_t, place_rows = torch.tensor(
                    [place_idx, [bank.rows[n] for n in place_idx]], dtype=torch.long,
                    device='cpu').to(bank.table.device, non_blocking=True).unbind()
            object.__setattr__(bank, 'rows_read_meta', (keep_mask, place_t, place_rows, through))
        return bank

    @staticmethod
    def release(bank):
        """Release the prepared Pi reads when their opening ends."""
        object.__setattr__(bank, 'read_basis', None)
        object.__setattr__(bank, 'place_axes', None)
        # A checkpoint replay closure may still own this bank after the
        # space has dropped it. It must not keep the spent opening graph.
        if not torch.compiler.is_compiling() and bank.table.grad_fn is not None:
            object.__setattr__(bank, 'table', bank.table.detach())

    def _content_codes(self, bank):
        """Place-only rows have wildcard bounds for recognition but no .what."""
        ids = getattr(bank, 'row_ids', None)
        if ids is None:
            return bank.codes
        located = (self.place_mask | self.where_mask).index_select(0, ids)
        return bank.codes.masked_fill(located[:, None], 0.)

    def prepare_locations(self, bank):
        """Align native Pi rows to their own extent, once at the sensory opening."""
        widths = [0 if row in self.place_rows or row in self.conjunctions
                  or row in self._retired_ephemeral_rows or self.is_value(row)
                  else form_geometry(self, row, width_only=True)[0] for row in bank.rows]
        # perceive() admits only native rows of the selected extent.
        # Their largest equivalence class bounds a leaf without a GPU count.
        from collections import Counter
        counts = Counter(w for w in widths if w > 0)
        object.__setattr__(bank, 'response_width', max(counts.values(), default=1))
        object.__setattr__(bank, 'native_width', bank.row_ids.new_tensor(widths))

    def sensory_cache(self, bank):
        """A walk-local view of fixed sensory drives, before attention and coverage.

        Preserve the separate live location factor so stamping .state leaves
        multiplication order and the registry gradient intact. Explicit state
        tables require a fresh read when their stamped state is replaced.
        """
        if (bank.read_basis is None or has_state(bank.table, bank.width)
                or (self.conjunctions and (not self.full or any(
                    row in self.conjunctions and row not in self.place_rows for row in bank.rows)))):
            return bank
        from Salience import rows_read
        part, whole, live, _ = bank.read_basis
        cached = bank._with_table(bank.table, read_basis=bank.read_basis)
        object.__setattr__(cached, 'cortex', (part * whole, live, rows_read(self, bank)))
        return cached

    def perceive(self, tick):
        """PS.forward for a cached encounter. Keep each Pi witness at its own location."""
        from LookNetwork import spatial_match
        bank = tick.bank
        located = bank.native_width is not None
        field = self.read_bank(bank, tick.activity, located=located)
        if not located:
            from GraphPump import gate
            return tick._replace(percepts=gate(field, tick.expectation, tick.beta, two_way=tick.prediction is not None),
                                 wires=tick.owner._reading_wires(bank, None))
        direction = tick.location
        location = None
        if direction is not None:
            match = [spatial_match(bank, lane, activity=tick.activity) for lane in direction.unbind(-1)]
            location = 2 * torch.sigmoid(torch.stack(match, -1))
        if tick.region is not None:
            # An imagined phrase lights its entire extent, including each
            # constituent. Leave ordinary sensory pumps untouched.
            lo, hi = tick.region.unbind(-1)
            start, end = bank.span.unbind(-1)
            inside = (start >= lo[:, None]) & (end <= hi[:, None]) & (end > start)
            aperture = torch.where((hi > lo)[:, None], inside, True)[..., None]
            location = aperture if location is None else location * aperture
        events, focus = occurrence_gate(field.events, tick.expectation, location, tick.beta,
                                        two_way=tick.prediction is not None, return_focus=True)
        # Containment alone must not turn a union of parts into a new identity.
        # Only a witnessed row of this extent can be a native motor address.
        extent = bank.span[..., 1] - bank.span[..., 0]
        native = (bank.native_width[:, None, None] == extent[None]) & (extent > 0)[None]
        support = events * native[..., None]
        wires = region_of(bank.table, bank.width)[..., 0]
        field = replace(field, values=events, events=support, perception=field.values,
                        attention=focus, shared_instant=bank.shared_instant)
        return tick._replace(percepts=field, wires=wires)

    def image_banks(self, bank, activity):
        O_text, K_text, R_text = bank.image_offset
        text_bank = replace(
            bank,
            rows=bank.rows[:R_text],
            codes=bank.codes[:R_text],
            span=bank.span[:, :O_text],
            token=bank.token[:, :O_text],
            time=bank.time[:, :O_text],
            table=bank.table[:, :O_text],
            activity=bank.activity[:, :O_text],
            where=bank.where[:, :K_text],
            when=bank.when[:, :K_text],
            when_band=None if bank.when_band is None else bank.when_band[:, :K_text],
            things=None,
            values=None,
            image_rows=(),
            image_offset=None,
        )
        if bank.part_support is not None:
            object.__setattr__(text_bank, 'part_support', bank.part_support[:R_text, :, :O_text])
        img_rows = tuple(bank.image_rows)
        pos_map = {r: i for i, r in enumerate(bank.rows)}
        img_codes = (
            bank.codes.index_select(
                0, torch.tensor([pos_map[r] for r in img_rows],
                                dtype=torch.long, device=bank.codes.device))
            if img_rows else bank.codes.new_empty(0, bank.width)
        )
        img_token = bank.token[:, O_text:]
        img_token = torch.where(img_token >= 0, img_token - K_text, -1)
        img_things = (
            None if bank.things is None else tuple(
                tuple((o - O_text, tuple((off, p - O_text) for off, p in members))
                      for o, members in stream)
                for stream in bank.things
            )
        )
        img_bank = replace(
            bank,
            rows=img_rows,
            codes=img_codes,
            span=bank.span[:, O_text:],
            token=img_token,
            time=bank.time[:, O_text:],
            table=bank.table[:, O_text:],
            activity=(bank.activity if activity is None else activity)[:, O_text:],
            where=bank.where[:, K_text:-1],
            when=bank.when[:, K_text:-1],
            when_band=None,
            things=img_things,
            values=None if bank.values is None else bank.values[:, O_text:],
            image_rows=(),
            image_offset=None,
        )
        return text_bank, img_bank, pos_map

    def read_bank(self, bank, activity=None, look=None, *, fixation=None, located=False):
        """The basic percepts of a bank's readings over a look's table
        (``look``, or every occurrence, :func:`attended`), each occurrence
        present to the degree of ``activity`` ``[B, occurrences]`` (its own
        where not given).

        A row's value at an attended percept is the product of its entries
        there: on the what, for where the percept holds the row's parts and
        the row's wholes hold the percept (:func:`held_at`), and nothing
        against (item 1.4, §10.2: evidence at order zero is for); on the
        where and the when, :meth:`place_factor`.
        Under ``basicFullMatrices`` a where row is read over the where field
        (:meth:`read_where`): at an attended percept over the places read
        there, at a reading over the places read in it; otherwise a
        conjunction is the sparse first Pi over its members' rows.
        A reading's value is the greatest over the attended percepts it
        holds."""
        from PerceptField import PerceptField
        if bank.image_plan is not None and look is None and fixation is None:
            return bank.image_plan.read(bank, activity)
        if (bank.values is not None or bank.image_offset is not None) and (look is not None or fixation is not None):
            # A fixation may be a pixel, a word, or a larger part. Gather
            # its occurrences from the same readings as the opening.
            wide = self.read_bank(bank, activity)
            look = attended(bank) if look is None else look
            events = wide.events.gather(2, look.index[None, ..., None].expand(
                wide.events.shape[0], -1, -1, 2)) * look.filled[None, ..., None]
            if fixation is None:
                where, when, band = bank.where, bank.when, bank.when_band
                inside, around = extent_members(look.span, where)
                scope = (inside | around) & look.filled[:, None]
                token = look.token
            else:
                where, when, band, scope, token = fixation_aperture(bank, look, fixation)
            return PerceptField(bank.row_keys, scoped_max(events, scope), events, look.span,
                where, when, None, band, None, None, token, look.index, True, row_tensor=bank.row_ids, codes=self._content_codes(bank))
        if bank.values is not None and bank.image_offset is None:
            if activity is not None:
                bank = replace(bank, activity=activity)
            events = self.value_events(bank) if bank.rows else bank.table.new_zeros(0, *bank.token.shape, 2)
            indices = torch.arange(bank.token.shape[1], device=bank.token.device)
            return PerceptField(bank.row_keys, self.read_values(bank, events), events, bank.span,
                bank.where, bank.when, when_band=bank.when_band, reading=bank.token,
                index=torch.where(bank.token >= 0, indices, -1), row_tensor=bank.row_ids, codes=self._content_codes(bank))
        if bank.image_offset is not None:
            O_text, K_text, R_text = bank.image_offset
            text_bank, img_bank, pos_map = self.image_banks(bank, activity)
            sentence = self.read_bank(text_bank, None if activity is None else activity[:, :O_text])
            B, O_total = bank.token.shape
            O_img = O_total - O_text
            img_rows, img_token = img_bank.rows, img_bank.token
            image = self.read_bank(img_bank)
            events_img, lanes_img = image.events, image.values
            own = set(img_rows)
            N = len(bank.rows)
            K_img = lanes_img.shape[2]
            kept = torch.tensor([key[1] not in own for key in sentence.keys], device=lanes_img.device)
            position = torch.tensor(
                [pos_map[row] for row in img_rows], device=lanes_img.device, dtype=torch.long)
            pad = lambda x, n: F.pad(x, (0, 0, 0, 0, 0, 0, 0, n))
            said = pad(sentence.values * kept[:, None, None, None].to(sentence.values), N - len(sentence.keys))
            shown = lanes_img.new_zeros(N, B, K_img, 2).index_copy(0, position, lanes_img.to(sentence.values))
            # The joint reading, last: a row's words and its scene together
            # at their one opening, each percept as present as its own
            # readings have it (``ImagePercepts``: the bank gives it the
            # bracket from the words to the scene, and no moment where a row
            # has not both).
            both = (bank.when[:, -1, 1] > bank.when[:, -1, 0]).to(said)[None, :, None, None]
            most = lambda lanes: (lanes.amax(2, keepdim=True) if lanes.shape[2]
                                  else lanes.new_zeros(N, B, 1, 2))
            joint = (most(said) + most(shown)) * both
            values = torch.cat((said, shown, joint), 2)
            events = torch.cat((
                pad(sentence.events * kept[:, None, None, None].to(sentence.events), N - len(sentence.keys)),
                events_img.new_zeros(N, B, O_img, 2).index_copy(0, position, events_img.to(sentence.events)),
            ), 2)
            boundaries = None if sentence.boundaries is None else F.pad(
                sentence.boundaries * kept[None, :, None, None, None].to(sentence.boundaries),
                (0, 0, 0, K_img + 1, 0, 0, 0, N - len(sentence.keys)))
            occurrence = torch.arange(O_img, device=bank.token.device)[None] + O_text
            real_img = img_token >= 0
            reading = torch.cat((sentence.reading, torch.where(real_img, bank.token[:, O_text:], -1)), 1)
            index = torch.cat((sentence.index, torch.where(real_img, occurrence, -1)), 1)
            return PerceptField(
                bank.row_keys, values, events, bank.span.to(sentence.spans),
                bank.where.to(sentence.where), bank.when.to(sentence.when),
                sentence.percept_where,
                None if sentence.when_band is None else bank.when_band.to(sentence.when_band),
                boundaries, sentence.parts, reading, index, sentence.narrowed, codes=self._content_codes(bank),
            )
        basis = bank.read_basis if look is None else None
        cortex = bank.cortex if located and look is None else None
        own = bank.activity if activity is None else activity
        if cortex is not None:
            # The full table is already in occurrence order.
            filled = bank.span[..., 1] > bank.span[..., 0]
            index = torch.arange(filled.size(1), device=filled.device)[None].expand_as(filled)
            look = Attended(index, filled, bank.table, bank.span,
                            torch.where(filled, bank.token, -1), bank.time)
            presence = own.to(bank.table) * filled
        else:
            if look is None:
                look = attended(bank)
            presence = own.to(look.table).gather(1, look.index) * look.filled                  # [B, A]
        rows = bank.rows
        if located:
            token = look.token
            where = look.span
            when = bank.when.gather(1, token.clamp_min(0)[..., None].expand(-1, -1, 2))
            when = when.masked_fill((token < 0)[..., None], 0)
            band = when_of(look.table, bank.width)[..., 0]
            scope = None
        elif fixation is None:
            where, when, band = bank.where, bank.when, bank.when_band
            token = look.token
            scope = None if activity is None else reading_scope(bank, where.shape[1]).gather(
                2, look.index[:, None].expand(-1, where.shape[1], -1)) & look.filled[:, None]
        else:
            where, when, band, scope, token = fixation_aperture(bank, look, fixation)
        K = where.shape[1]

        def by_reading(x):
            """``[n, B, A, 2]`` joined over each reading's attended percepts."""
            if scope is not None:
                return scoped_max(x, scope)
            slot = torch.where(token >= 0, token, K)
            out = x.new_zeros(x.shape[0], x.shape[1], K + 1, 2)
            return out.scatter_reduce(2, slot[None, ..., None].expand_as(x), x, 'amax')[:, :, :K]
        attention = None
        if has_state(look.table, bank.width):
            focus = state_of(look.table, bank.width)[None, ..., 2:, 0]
            attention = focus if located else by_reading(focus)
        B, A = presence.shape
        if cortex is not None or basis is not None or rows:
            if cortex is not None:
                content, factor, _ = cortex
            elif basis is None:
                part, whole = held_at(bank, look.table, occurrences=look.index)
                factor = self.place_factor(look.table, rows)
            else:
                part, whole, factor = (
                    value.gather(2, look.index[None].expand(value.shape[0], -1, -1)) for value in basis[:3])
            if cortex is None:
                content = part * whole
            at = presence[None] * factor
            # Evidence at order zero is for (item 1.4, §10.2): a row is read
            # where its parts are found under its wholes, and nothing is read
            # against it. What tells against a concept is another row found
            # at the place, by a weight its Sigma learns.
            own = torch.stack((content * at, torch.zeros_like(at)), -1)
            if self.full:
                where_meta = getattr(bank, 'where_meta', None)
                events = self.read_where(own, rows, where_meta=where_meta)
                if cortex is None and self.conjunctions:
                    non_place = [n for n, r in enumerate(rows) if r in self.conjunctions and r not in self.place_rows]
                    if non_place:
                        lanes = list(events)
                        members = [('bp', r) for r in rows]
                        for n in non_place:
                            lanes[n] = self.pi(torch.stack(lanes), (rows[n],), members)[0]
                        events = torch.stack(lanes)
            else:
                if not self.conjunctions:
                    events = own
                else:
                    lanes = list(own)
                    # Members come before the conjunctions over them.
                    members = [('bp', r) for r in rows]
                    for n, row in enumerate(rows):
                        if row in self.conjunctions:
                            lanes[n] = self.pi(torch.stack(lanes), (row,), members)[0]
                    events = torch.stack(lanes)
            if located:
                return PerceptField(bank.row_keys, events, events, look.span, where, when,
                                    when_band=band, reading=token, index=look.index, attention=attention,
                                    row_tensor=bank.row_ids, codes=self._content_codes(bank))
            if self.full:
                values = self.read_where(by_reading(events), rows, where_meta=where_meta)
                if self.conjunctions:
                    non_place = [n for n, r in enumerate(rows) if r in self.conjunctions and r not in self.place_rows]
                    if non_place:
                        lanes = list(values)
                        members = [('bp', r) for r in rows]
                        for n in non_place:
                            lanes[n] = self.pi(torch.stack(lanes), (rows[n],), members)[0]
                        values = torch.stack(lanes)
            else:
                values = by_reading(events)
            boundaries = torch.stack((by_reading(torch.stack((part * at, torch.zeros_like(at)), -1)),
                                      by_reading(torch.stack((part * whole * at, torch.zeros_like(at)), -1))))
        else:
            events = look.table.new_zeros(0, B, A, 2)
            values = look.table.new_zeros(0, B, K, 2)
            boundaries = values.new_zeros(2, *values.shape)
        if torch.compiler.is_compiling() and getattr(bank, 'row_ids', None) is not None:
            row_keys = ()
        else:
            row_keys = bank.row_keys if getattr(bank, 'row_keys', None) is not None else tuple(('bp', row) for row in rows)
        return PerceptField(row_keys, values, events, look.span,
            where, when, None, band, boundaries, None, token, look.index, scope is not None,
            row_tensor=getattr(bank, 'row_ids', None), codes=self._content_codes(bank), attention=attention)

    def intensity_what(self, values):
        """Look up intensity codes without admitting a new level.

        The endpoints are known from the start. An interior level takes
        its own code when it gains a seat. Every unseated interior level
        has the ignoto code, with no parts and all properties.
        """
        level = self.fall(values)
        known = (level == 0) | (level == len(self.levels) - 1) | (self.level_seats[level] != 0)
        felt = self.levels[level]
        parts = self.value_code(felt, self.identity_width)
        wholes = self.value_whole(felt)
        return torch.cat((parts * known[..., None], torch.where(known[..., None], wholes, 1.)), -1)

    def value_bank(self, values, places, *, registry, when_encoding, time=0, interval=None, observed=None,
                   state=None, state_encoding=None, parallel_state=None):
        """An image's bank of occurrences (:class:`PerceptBank`), its rows to
        be named: each place of ``places`` ``[B, A, 2]`` whose intensity in
        ``values`` ``[B, A]`` is observed is an occurrence. Without an explicit
        observation mask, positive values are the occurrences. Its ``.what`` is
        the code of the level it falls to on one lane, its
        ``.where`` the twelve wires of its place, its ``.when`` the moment ``time``. The
        readings are each place, then the bracket over them all; a place with
        nothing at it is no occurrence (an empty span)."""
        B, A = values.shape
        real = values > 0 if observed is None else observed
        span = torch.where(real[..., None], places, places[..., :1].expand(-1, -1, 2))
        token = torch.where(real, torch.arange(A, device=values.device)[None], -1)
        if interval is None:
            # Standalone banks have no sentence to inherit.
            interval = places.new_tensor([time, time + 1]).view(1, 1, 2)
        time = torch.where(real, interval[..., 0], -1)
        what = self.intensity_what(values) * real[..., None]
        wires = registry.span_band(places).detach().to(what)
        ticks = when_encoding.encode(time.clamp_min(0)).to(what) * real[..., None]
        lanes = lambda c: torch.stack((c, 1 - c), -1) * real[..., None, None]
        wire_lanes = torch.cat((lanes(wires), lanes(ticks)), -2)
        use_state = self.parallel_state if parallel_state is None else bool(parallel_state)
        if state is None and not use_state:
            table = muxed(what, wire_lanes)
        else:
            from Spaces import StateEncoding
            enc = StateEncoding() if state_encoding is None else state_encoding
            state_val = what.new_zeros(B, A) if state is None else torch.as_tensor(state, device=what.device, dtype=what.dtype)
            if state_val.ndim == 4 and state_val.shape[-2:] == (STATE_WIRES, 2):
                s_lanes = state_val * real[..., None, None]
            else:
                s_wires = enc.encode(state_val).to(what)
                s_lanes = lanes(s_wires)
            s_lanes = _sensory_wires(real, s_lanes, real)
            table = muxed_with_state(what, wire_lanes, s_lanes)
        bracket = torch.stack((places[:, 0, 0], places[:, -1, 1]), -1)
        where = torch.cat((places, bracket[:, None]), 1)
        activity = real.to(what)
        # Half-open intervals match the word and scalar readers. Neither
        # padding nor an empty bank contributes a simultaneous factor.
        live = torch.cat((real, real.any(1, keepdim=True)), 1)
        when = torch.where(live[..., None], interval, -1)
        return PerceptBank((), what.new_zeros(0, self.width), span, token, time, table, activity,
                           where, when, self.width, self.identity_width,
                           when_encoding.encode(when[..., 0].clamp_min(0)).to(what) * live[..., None], registry,
                           values=values.to(self.value_codes) * real)

    def aperture(self, run):
        """The places of ``run`` (each a tuple of coordinates) that a part
        holds: those nearer its centre, the middle place of its box, than
        ``part_sigma`` on every axis; the whole run where it is 0."""
        if not self.part_sigma:
            return run
        low, high = tuple(map(min, zip(*run))), tuple(map(max, zip(*run)))
        centre = tuple((l + h) // 2 for l, h in zip(low, high))
        return [p for p in run if all(abs(a - c) < self.part_sigma for a, c in zip(p, centre))]

    def span(self):
        """The most places the aperture holds on an axis, ``2 sigma - 1``:
        those nearer its centre than ``part_sigma``."""
        return 2 * self.part_sigma - 1

    def weights(self, offsets):
        """The Gaussian of the aperture at each of a part's places
        (``offsets`` from its box's origin), ``exp(-d^2 / 2 sigma^2)`` of the
        distance ``d`` from the centre of its box; one at every place where
        ``part_sigma`` is 0."""
        offsets = torch.tensor(offsets, dtype=self.levels.dtype, device=self.levels.device)
        if not self.part_sigma:
            return torch.ones(len(offsets), device=offsets.device, dtype=offsets.dtype)
        centre = offsets.amax(0) / 2
        return torch.exp(-(offsets - centre).square().sum(-1) / (2 * self.part_sigma ** 2))

    def with_things(self, bank, percepts):
        """An image's bank with its things: as a word is a run of letters
        between spaces, a thing is a run of touching places that are not
        background, places that touch by a side on any axis of the box. Of
        each run, a part holds the places within the aperture about its
        centre (:meth:`aperture`); each part of more than one place is a thing,
        adjacent atoms combined as letters are: its basic
        percept is perceived from its pixels' rows ``percepts`` ``[B, A]``
        (:meth:`perceive_thing`), and it is an occurrence of its own after
        the pixels', with a reading of its own after the bracket. Its
        ``.where`` is the box of its places (from the address of its least
        corner to past that of its greatest), its wires those of the box's
        origin, its ``.what`` the greatest of its pixels' codes, its ``.when``
        the moment's. Returns the bank and each thing's row ``[B, things]``
        (``-1`` where none)."""
        from dataclasses import replace
        registry = bank.registry
        B, O = bank.token.shape
        K = bank.where.shape[1]
        real = (bank.span[..., 1] > bank.span[..., 0]) & (bank.values > 0)
        found = []
        for b in range(B):
            occurrences = real[b].nonzero().flatten().tolist()
            addresses = bank.span[b, occurrences, 0]
            places = registry.place(addresses.cpu()).tolist() if occurrences else []
            at = {tuple(p): (int(a), o) for p, a, o in zip(places, addresses.tolist(), occurrences)}
            seen, things = set(), []
            for start in at:
                if start in seen:
                    continue
                run, stack = [], [start]
                seen.add(start)
                while stack:
                    p = stack.pop()
                    run.append(p)
                    for axis in range(len(p)):
                        for step in (-1, 1):
                            q = p[:axis] + (p[axis] + step,) + p[axis + 1:]
                            if q in at and q not in seen:
                                seen.add(q)
                                stack.append(q)
                run = self.aperture(run)
                if len(run) < 2:
                    continue
                low, high = tuple(map(min, zip(*run))), tuple(map(max, zip(*run)))
                run.sort(key=lambda p: at[p][0])
                offsets = [tuple(a - l for a, l in zip(p, low)) for p in run]
                row = self.perceive_thing(tuple((d, int(percepts[b, at[p][1]])) for d, p in zip(offsets, run)))
                box = registry.address(torch.tensor([low, high])).tolist()
                things.append((row, box[0], box[1] + 1, [at[p][1] for p in run], offsets))
            found.append(things)
        T = max(map(len, found), default=0)
        rows = torch.full((B, T), -1, dtype=torch.long, device=bank.token.device)
        if not T:
            return bank, rows
        span, token, time, table, activity, where, kept, values = [], [], [], [], [], [], [], []
        empty_table = bank.table.new_zeros(bank.table.shape[2:])
        for b, things in enumerate(found):
            first = int(bank.where[b, 0, 0])
            listed = []
            for t in range(T):
                if t < len(things):
                    row, lo, hi, members, offsets = things[t]
                    rows[b, t] = row
                    what = what_of(bank.table[b, members], self.width).amax(0)
                    wires = registry.span_band(torch.tensor((lo, hi), device=bank.table.device)).detach().to(what)
                    table.append(muxed(what, torch.cat((torch.stack((wires, 1 - wires), -1),
                                                        wires_of(bank.table[b, members[0]], self.width)[WHERE_WIRES:]), 0)))
                    span.append((lo, hi))
                    token.append(K + t)
                    time.append(int(bank.time[b, members[0]]))
                    activity.append(1.)
                    values.append(bank.values[b, members].amax())
                    where.append((lo, hi))
                    listed.append((O + t, tuple(zip(offsets, members))))
                else:
                    table.append(empty_table)
                    span.append((first, first))
                    token.append(-1)
                    time.append(-1)
                    activity.append(0.)
                    values.append(bank.values.new_zeros(()))
                    where.append((first, first))
            kept.append(tuple(listed))
        long = lambda x: torch.tensor(x, dtype=torch.long, device=bank.span.device).reshape(B, T, *torch.tensor(x).shape[1:])
        tokens = long(token)
        live = (tokens >= 0)[..., None]
        moment = torch.where(live, bank.when[:, -1:], -1)
        bands = bank.when_band
        if bands is not None:
            bands = torch.cat((bands, torch.where(live, bands[:, -1:], 0.)), 1)
        return replace(bank,
                       span=torch.cat((bank.span, long(span)), 1),
                       token=torch.cat((bank.token, tokens), 1),
                       time=torch.cat((bank.time, long(time).to(bank.time)), 1),
                       table=torch.cat((bank.table, torch.stack(table).reshape(B, T, *bank.table.shape[2:])), 1),
                       activity=torch.cat((bank.activity, torch.tensor(activity, device=bank.activity.device).to(
                           bank.activity).reshape(B, T)), 1),
                       where=torch.cat((bank.where, long(where).to(bank.where)), 1),
                       when=torch.cat((bank.when, moment), 1), when_band=bands,
                       things=tuple(kept),
                       values=torch.cat((bank.values, torch.stack(values).reshape(B, T)), 1)), rows

    def thing_at(self, row, where, registry):
        """A thing's row put back at a reading whose box is ``where``
        ``(lo, hi)``: the address of each of its parts and the part's row,
        each at its place from the box's origin, where the reading's box is
        the row's own; none otherwise."""
        lo, hi = map(int, where)
        if hi <= lo:
            return []
        arrangement = self.things[int(row)]
        low, high = registry.place(torch.tensor([lo, hi - 1])).tolist()
        own = [max(offset[a] for offset, _ in arrangement) + 1 for a in range(len(low))]
        if [h - l + 1 for l, h in zip(low, high)] != own:
            return []
        at = registry.address(torch.tensor([[l + d for l, d in zip(low, offset)] for offset, _ in arrangement]))
        return list(zip(at.tolist(), (part for _, part in arrangement)))

    @staticmethod
    def reconstruct_place(pixels, by_pixels, things, by_things):
        """Project two recovered readings of the same place back to one value.

        Both incident observations read that coordinate with coefficient one.
        Their normalized transpose sums the available estimates and divides by
        the number of rows observing it. Observed black counts as a reading.
        """
        count = by_pixels.to(pixels) + by_things.to(pixels)
        return (pixels * by_pixels + things * by_things) / count.clamp_min(1.)

    def thing_back(self, rows, degree, where, registry, lo, hi):
        """The way back of things: at each place of the addresses ``lo`` to
        ``hi``, the centroid of the part that a thing's row of ``rows`` read
        for at a reading (``degree`` ``[rows, B, readings]`` above zero, at
        the readings ``where`` ``[B, readings, 2]``) gives back there, its
        parts in their order at their places (:meth:`thing_at`), times that
        degree; the greatest where several give one back. And whether any
        gives one back, ``[B, places]``."""
        B, P = where.shape[0], hi - lo
        flat, value = [], []
        for t, b, e in (degree.detach() > 0).nonzero().tolist():
            for address, part in self.thing_at(rows[t], where[b, e].tolist(), registry):
                if lo <= address < hi:
                    flat.append(b * P + address - lo)
                    value.append(degree[t, b, e] * self.felt([part])[0].to(degree))
        back = degree.new_zeros(B * P)
        read = torch.zeros(B * P, dtype=torch.bool, device=degree.device)
        if flat:
            index = torch.tensor(flat, device=degree.device)
            back = back.scatter_reduce(0, index, torch.stack(value), 'amax')
            read[index] = True
        return back.reshape(B, P), read.reshape(B, P)

    @staticmethod
    def image_scope(bank):
        B, K = bank.where.shape[:2]
        real = bank.span[..., 1] > bank.span[..., 0]
        holds = ((bank.span[:, None, :, 0] >= bank.where[..., :1]) & (bank.span[:, None, :, 1] <= bank.where[..., 1:])
                 & real[:, None])                                                      # [B, K, O]
        # A thing's reading is its own occurrence's alone, as a pixel's is.
        things = [(b, o) for b, found in enumerate(bank.things or ()) for o, _ in found]
        if things:
            lanes_at, occurrences = (torch.tensor(i, device=holds.device) for i in zip(*things))
            tokens = bank.token[lanes_at, occurrences]
            address = lanes_at * (K + 1) + torch.where(tokens >= 0, tokens, K)
            alone = torch.zeros(B * (K + 1), dtype=torch.bool, device=holds.device).scatter(
                0, address, True).reshape(B, K + 1)[:, :K]
            holds = holds & ~alone[..., None]
        # Fixed reading axes: the mask remains a device value through the
        # recurrent scan. Never enumerate a data-dependent nonzero on host.
        multiple = (holds.sum(-1) > 1).any(0)
        return holds, multiple

    def read_values(self, bank, events=None):
        """The Pi over values: each row of an image's bank at each of its
        readings, ``[rows, B, readings, 2]``, each occurrence read as a form
        is, by its part and its whole on two lanes, and by the row's entries
        on the wires (:meth:`value_events`). A reading's value is the
        greatest over the occurrences it holds; under ``basicFullMatrices``
        a where row is then read over the where field of the reading
        (:meth:`read_where`). Under an aperture
        (``part_sigma`` above zero), a value's row is read at no reading wider
        than the aperture holds (:meth:`span`), so at one it is never read
        over two places at once. Otherwise a conjunction
        is the first Pi over its members' readings, and a member reads what
        its holders add (:meth:`held`). A thing's reading holds its own
        occurrence alone, where a thing's row reads and no pixel's
        (:meth:`thing_events`); the bracket holds the things' occurrences
        with the pixels'."""
        rows = list(bank.rows)
        B, K = bank.where.shape[:2]
        if not rows:
            return bank.table.new_zeros(0, B, K, 2)
        if events is None:
            events = self.value_events(bank)                                           # [R, B, O, 2]
        # Each occurrence lies in its own reading; a reading that holds
        # several (the bracket) is the greatest over them.
        slot = torch.where(bank.token >= 0, bank.token, K)
        own = events.new_zeros(len(rows), B, K + 1, 2).scatter_reduce(
            2, slot[None, ..., None].expand_as(events), events, 'amax')[:, :, :K]
        holds, multiple = self.image_scope(bank)
        readings = []
        for k in range(K):
            held = (events * holds[None, :, k, :, None].to(events)).amax(2)
            readings.append(torch.where(multiple[k], torch.maximum(own[:, :, k], held), own[:, :, k]))
        lanes = torch.stack(readings, 2)
        if self.part_sigma:
            wide = (bank.where[..., 1] - bank.where[..., 0]) > self.span()              # [B, K]
            value = torch.tensor([self.is_value(row) for row in rows], device=wide.device)
            lanes = lanes * ~(value[:, None, None, None] & wide[None, ..., None])
        if self.full:
            lanes = self.read_where(lanes, rows)
            non_place = [n for n, r in enumerate(rows) if r in self.conjunctions and r not in self.place_rows]
            if not non_place:
                return lanes
            lanes = list(lanes)
            members = [('bp', r) for r in rows]
            for n in non_place:
                lanes[n] = self.pi(torch.stack(lanes), (rows[n],), members)[0]
            return torch.stack(lanes)
        lanes = list(lanes)
        members = [('bp', r) for r in rows]
        for n, row in enumerate(rows):
            if row in self.conjunctions:
                lanes[n] = self.pi(torch.stack(lanes), (row,), members)[0]
        return torch.stack(lanes)

    def lookup_rows(self, rows, *, valid=None, candidates=None, from_bank=False):
        from Meaning import require_sentence_tensor
        if from_bank:
            bank_fn = getattr(self, '_active_sentence_bank_fn', None)
            bank = None if bank_fn is None else bank_fn()
            if bank is None or bank.codes is None:
                raise ValueError('no active sentence percept bank')
            return bank.lookup_rows(rows, valid=valid)
        rows = torch.as_tensor(rows, device=self.value_codes.device, dtype=torch.long)
        valid = torch.ones_like(rows, dtype=torch.bool) if valid is None else valid
        require_sentence_tensor((~valid | ((rows >= 0) & (rows < len(self.index)))).all(),
                                'unavailable basic percept row')
        if candidates is not None:
            if not candidates:
                require_sentence_tensor(~valid.any(), 'missing basic percept in lexical bank')
                return self.value_codes.new_zeros(*rows.shape, self.width)
            names = rows.new_tensor(candidates)
            at = torch.searchsorted(names, rows.contiguous()).clamp_max(len(names) - 1)
            require_sentence_tensor((~valid | (names[at] == rows)).all(),
                                    'missing basic percept in lexical bank')
            codes = torch.stack(self._codes_for(candidates))
            return torch.where(valid[..., None], codes[at], 0.)
        selected, inverse = torch.unique(rows[valid], return_inverse=True)
        result = self.value_codes.new_zeros(*rows.shape, self.width)
        if len(selected):
            codes = torch.stack(self._codes_for(selected.tolist()))
            result[valid] = codes[inverse]
        return result

    def boundary_rows(self, rows, *, valid=None, role, candidates=None):
        code = self.lookup_rows(rows, valid=valid, candidates=candidates)
        if role == 0:
            return torch.cat((code[..., :self.identity_width],
                              torch.zeros_like(code[..., self.identity_width:])), -1)
        return torch.cat((torch.ones_like(code[..., :self.identity_width]),
                          code[..., self.identity_width:]), -1)

    def property_presence(self, counts, rows, *, uses_wholes=None):
        """Meet each addressed percept's live primitive memberships at its word."""
        from Meaning import require_sentence_tensor
        if counts.shape[:-2] != rows.shape[:-1]:
            raise ValueError('basic percept presence must align to word locations')
        # Only the properties a percept addresses are read: a read of every
        # property at every run would be runs by properties by bytes.
        weights = self.whole.primitive_properties.coefficients()
        cached = self.__dict__.get('_property_members')
        if (cached is None or cached[0] is not self.index or cached[1] != len(self.index)
                or cached[2].device != rows.device):
            # A basic row's ordered whole references are set at reservation.
            # Restore replaces the index. A changed form cover updates its
            # parts but keeps its wholes.
            # A value's row holds no primitive property: its whole is a
            # value, and so is a thing's, the greatest of its pixels'.
            things = getattr(self, 'things', ())
            valued = [bool(self.is_value(row)) or row in things for row in range(len(self.index))]
            groups = [() if value else pair[1]
                      for value, pair in zip(valued, self.occurrences[:len(self.index)])]
            width = max(map(len, groups), default=0)
            pad = torch.iinfo(torch.long).min
            directory = torch.tensor([list(group) + [pad] * (width - len(group)) + [int(value)]
                                      for group, value in zip(groups, valued, strict=True)]
                                     + [[pad] * width + [0]], dtype=torch.long, device='cpu')
            directory = directory.to(rows.device, non_blocking=True)
            has_any_whole = any(bool(group) for group in groups)
            cached = self.index, len(self.index), directory[:, :width], directory[:, width].bool(), has_any_whole
            self.__dict__['_property_members'] = cached
        members = cached[2]
        known = (rows >= 0) & (rows < len(self.index))
        known = known & ~cached[3][torch.where(known, rows, len(self.index))]
        neutral = known.unsqueeze(-2).expand(*counts.shape[:-1], rows.shape[-1]).to(weights)
        if not members.shape[1] or uses_wholes is False:
            return neutral
        refs = members[torch.where(known, rows, len(self.index))]
        held = refs != torch.iinfo(torch.long).min
        if (not torch.compiler.is_compiling() and uses_wholes is None
                and torch.is_grad_enabled() and weights.requires_grad):
            # With no addressed member the scalar reader has no parameter in
            # its graph. Preserve absent gradients for the optimizer.
            if not cached[4] or not bool(held.any()):
                return neutral
        size = weights.shape[0]
        require_sentence_tensor((~held | ((refs >= -size) & (refs < size))).all(),
                                'basic percept whole outside primitive inventory', IndexError)
        if not size:
            return neutral
        ids = torch.where(held, refs.remainder(size), 0)
        # The intersection read of ``on_counts`` at each run, of each
        # addressed property: the least coefficient over the run's bytes.
        present = counts.to(weights) > 0
        addressed = weights[ids.flatten(-2)].unsqueeze(-3)
        read = torch.where(present.unsqueeze(-2), addressed, 1.).amin(-1)
        read = read * (counts.sum(-1, keepdim=True) > 0).to(read)
        values = read.unflatten(-1, refs.shape[-2:])
        minimum = values.masked_fill(~held.unsqueeze(-3), torch.inf).amin(-1)
        return torch.where(held.any(-1).unsqueeze(-2), minimum, neutral)

    def word_weights(self, counts, word_rows, *, candidates=None):
        # The declared word slab supplies one code seat per location in each
        # stream. Repeated words keep separate seats: deduplicating them would
        # give a compiled input an axis whose width changes between batches.
        valid = word_rows >= 0
        rows = word_rows[..., None]
        # The parts witness is the actual admitted basic occurrence at this
        # word; the property witness stays live through the native reader.
        if candidates is not None and not candidates:
            codes = self.lookup_rows(word_rows, valid=valid, candidates=candidates)
            return codes.new_zeros(word_rows.shape), codes
        presence = self.property_presence(counts.unsqueeze(-2), rows).squeeze(-2).squeeze(-1)
        weights = presence * valid
        return weights, self.lookup_rows(word_rows, valid=valid, candidates=candidates)

    def get_extra_state(self):
        from IndependentComponents import _pack_state
        return _pack_state(dict(version=2, occurrences=tuple(self.occurrences[:len(self.index)]), words=self.words, selectors=tuple(self.selectors.items()),
                                observations=tuple(self._observations.items()),
                                conjunctions=tuple(self.conjunctions.items()),
                                things=tuple(self.things.items()),
                                runs=tuple(self.runs.items()),
                                ephemeral_runs=tuple(self._ephemeral_runs.items()),
                                retired_ephemeral=tuple(sorted(self._retired_ephemeral_rows)),
                                free_ephemeral=tuple(self._free_ephemeral_rows),
                                forms=tuple((row, raw) for row, raw in self.forms.items() if raw is not None),
                                place_brackets=tuple((row, tuple(sorted(spans))) for row, spans
                                                     in self.place_rows.brackets.items()),
                                place_rows=tuple((row, (plus.tolist(), minus.tolist()))
                                                 for row, (plus, minus) in self.place_rows.items())))

    def set_extra_state(self, state):
        from IndependentComponents import _unpack_state
        state = _unpack_state(state)
        if state.get('version') not in (1, 2) or len(state['occurrences']) > self.capacity:
            raise ValueError('basic percept checkpoint disagrees with construction')
        if state.get('numeric_axes'):
            raise ValueError('fixed numeric axes have no level witnesses; an old numeric checkpoint cannot be imported')
        self._observations = dict(state.get("observations", ()))
        self.occurrences[:] = [None] * self.capacity
        self.index = {}
        self.pi.clear()
        self.value_pi.clear()
        self._pi_stamp = None
        self.conjunctions = {}
        self.things = {}
        self._form_roots, self.form_rows, self._keys = {}, {}, {}
        self.runs = {}
        self._ephemeral_runs = dict((bytes(raw), int(row)) for raw, row in state.get('ephemeral_runs', ()))
        self._retired_ephemeral_rows = set(map(int, state.get('retired_ephemeral', ())))
        self._free_ephemeral_rows = list(map(int, state.get('free_ephemeral', ())))
        saved_runs = dict((int(row), bytes(raw)) for row, raw in state.get('runs', ()))
        ephemeral_rows = set(self._ephemeral_runs.values())
        for row, raw in state.get('forms', ()):
            self._form_roots[int(row)] = bytes(raw)
            self.form_rows.setdefault(bytes(raw), []).append(int(row))
        conjunctions = dict(state.get('conjunctions', ()))
        things = dict(state.get('things', ()))
        place_rows = dict(state.get('place_rows', ()))
        self.place_rows.seats.clear()
        self.place_rows.brackets = {row: set(map(tuple, spans))
                                    for row, spans in state.get('place_brackets', ())}
        self._place_cone_rows = {}
        self._place_cone_bits.zero_()
        self._place_cone_keys.zero_()
        self._place_cone_used.zero_()
        self.place_mask.zero_()
        self.where_seats = {}
        self.where_mask.zero_()
        self.place_field.zero_()
        learned = self.where_entries.detach().clone()
        state_learned = None if self.state_entries is None else (
            self.state_entries.detach().clone(), self.entries.state_begun.clone())
        what = self.entries.what_entries
        kept = None if what is None else (what.detach().clone(), self.entries.what_begun.clone())
        field = self.entries.field_entries
        field_kept = None if field is None else (field.detach().clone(), self.entries.field_begun.clone())
        for row, (parts, wholes) in enumerate(state['occurrences']):
            if row in place_rows:
                plus, minus = place_rows[row]
                self.reserve_place(plus, minus)
                continue
            if row in self._retired_ephemeral_rows:
                tombstone = ('retired', row)
                self.index[tombstone] = row
                self._keys[row] = tombstone
                self.occurrences[row] = tuple(map(int, parts)), tuple(map(int, wholes))
                self._form_roots[row] = None
                self.pi.append([])
                self.value_pi.append([])
                continue
            if row in ephemeral_rows:
                parts_t, wholes_t = tuple(map(int, parts)), tuple(map(int, wholes))
                key = (parts_t, wholes_t)
                self.index[key] = row
                self._keys[row] = key
                self.occurrences[row] = parts_t, wholes_t
                self._form_roots[row] = None
                if row in saved_runs:
                    self.runs[row] = saved_runs[row]
                self._run_of(row, admit_part=False)
                self.pi.append(self.member_keys(row))
                self.value_pi.append(self.value_keys(row))
                self.revision += 1
                continue
            self.reserve(parts, wholes, members=conjunctions.get(row), thing=things.get(row))
        with torch.no_grad():
            # Only a place's row holds entries on the where and the when wires.
            self.where_entries.copy_(torch.where(self.place_mask[:, None], learned, 0.))
            self.when_entries.mul_(self.place_mask[:, None])
            if state_learned is not None:
                self.state_entries.copy_(state_learned[0])
                self.entries.state_begun.copy_(state_learned[1])
            if kept is not None and bool(kept[1].any()):
                # Learned weights on the what columns outlast the reservation.
                what.copy_(kept[0])
                self.entries.what_begun.copy_(kept[1])
            if field_kept is not None and bool(field_kept[1].any()):
                # So do the where rows' weights over the where field.
                field.copy_(field_kept[0])
                self.entries.field_begun.copy_(field_kept[1])
        self.words = dict(state['words'])
        self._word_row_index = None
        self.selectors = dict(state['selectors'])
        if state.get('scalar_state') is not None:
            import warnings
            warnings.warn('retired scalar sidecar cannot supply perceptual witnesses; relearn its definitions')

    def _load_from_state_dict(self, state, prefix, *args, **kwargs):
        # A checkpoint that stored the rows' codes: its width is checked, and
        # the codes are read again from the parts and wholes.
        codes = state.pop(prefix+'codes', None)
        state.pop(prefix+'against_codes', None)
        if codes is not None and codes.shape[-1] != self.width:
            raise ValueError(f'a basic percept code of this layout is {self.identity_width} parts and '
                             f'{self.property_width} wholes wide on each of two lanes; the checkpoint\'s '
                             f'is {codes.shape[-1]} wide on one lane')
        # Older checkpoints did not yet have value-bearing native endpoints.
        state.setdefault(prefix+'value_codes', torch.zeros_like(self.value_codes))
        state.setdefault(prefix+'value_count', torch.zeros_like(self.value_count))
        # Nor the alphabet of intensity: it starts as it is built, unlearned.
        for name in ('levels', 'level_meets', 'level_seats'):
            state.setdefault(prefix+name, getattr(self, name).detach().clone())
        super()._load_from_state_dict(state, prefix, *args, **kwargs)
        self.promoted_rows = set(self.promoted.nonzero().flatten().tolist())
