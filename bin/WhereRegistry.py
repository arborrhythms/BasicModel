"""A model's fixed address ranges for input, codebooks and live conceptual slots.

These addresses are coordinates, never keys into a content codebook. The
registry is model-local so constructing another model cannot move a slice.
"""
from types import MappingProxyType

import torch
from torch.nn import functional as F

#: The place of the first byte of text. The origin is the body; text lies
#: along the positive x axis, the model's own stores along the positive z
#: axis, and intensities off both axes (:func:`install_where_registry`).
TEXT_ORIGIN = (1, 0, 0)


class WhereRegistry:
    """Named ranges of addresses, each a box of places in the space of the
    ``.where``.

    A range is declared by its name and either a count, a line on the first
    axis, or a shape ``(w, h[, d])``, a box whose addresses run along x,
    then y, then z; a third member, the box's origin, may be given. Its
    origin is otherwise ``(its first address, 0, 0)``, so for a range
    declared by a count every place is ``(address, 0, 0)``. No two boxes
    share a place (the domains of two modalities do not overlap).
    """
    def __init__(self, capacities):
        from architecture import AXIS_WIRES, WHERE_AXES, WHEN_WIRES
        end, slices, boxes = 0, {}, {}
        for entry in capacities:
            name, extent = entry[0], entry[1]
            shape = tuple(int(n) for n in extent) if isinstance(extent, (tuple, list)) else (int(extent),)
            if len(shape) > WHERE_AXES or min(shape, default=0) < 0 or name in slices:
                raise ValueError('where ranges require unique names and nonnegative capacities')
            shape = shape + (1,) * (WHERE_AXES - len(shape))
            capacity = 1
            for n in shape:
                capacity *= n
            origin = (tuple(int(n) for n in entry[2]) if len(entry) > 2
                      else (end,) + (0,) * (WHERE_AXES - 1))
            if len(origin) != WHERE_AXES or min(origin) < 0:
                raise ValueError('a box has a place of whole numbers for its origin')
            # An explicit start preserves previously serialized occurrence intervals.
            if len(entry) > 3:
                if int(entry[3]) < end:
                    raise ValueError('where address ranges must be ordered and disjoint')
                end = int(entry[3])
            slices[name] = (end, end + capacity)
            boxes[name] = (origin, shape)
            end += capacity
        # A plain dict for the captured reader; a mapping proxy breaks capture.
        self._ranges = slices
        live = [(name, o, sh) for name, (o, sh) in boxes.items() if min(sh) > 0]
        for i, (a, oa, sa) in enumerate(live):
            for b, ob, sb in live[i + 1:]:
                if all(x < y + m and y < x + n for x, n, y, m in zip(oa, sa, ob, sb)):
                    raise ValueError(f'where ranges {a!r} and {b!r} share a place')
        self.slices = MappingProxyType(slices)
        self.boxes = MappingProxyType(boxes)
        self.capacity = end
        from Spaces import WhereEncoding
        self.encoding = WhereEncoding(nWhere=AXIS_WIRES * WHERE_AXES, nWhen=WHEN_WIRES,
                                      axes=WHERE_AXES).set_capacity(end)
        self.axes = tuple((a * AXIS_WIRES, (a + 1) * AXIS_WIRES) for a in range(WHERE_AXES))
        rows = [(lo, *self.boxes[name][0], *self.boxes[name][1])
                for name, (lo, hi) in self.slices.items() if hi > lo]
        self._box_table_cpu = torch.tensor(rows, dtype=torch.long).reshape(len(rows), -1)
        self._box_tables = {('cpu', 0): self._box_table_cpu}
        self.operations_origin = None
        self._operation_where_cache = {}

    def __getattr__(self, name):
        # The grid has a row for every address, so a registry that only
        # does address arithmetic never builds it. A model builds it when
        # the registry is installed, before any captured reader, and from
        # then on it is a plain attribute.
        if name == 'grid':
            self.grid = self._wires()
            return self.grid
        raise AttributeError(name)

    def _box_table(self, device):
        """Each live range's first address, origin and shape, ``[R, 1 + 2 * axes]``."""
        dev = torch.device(device)
        key = (dev.type, 0 if dev.index is None else dev.index)
        tables = self.__dict__.get('_box_tables')
        if tables is not None and key in tables:
            return tables[key]
        tbl = self._box_table_cpu.to(dev)
        if not torch.compiler.is_compiling():
            self.__dict__.setdefault('_box_tables', {})[key] = tbl
        return tbl

    def place(self, addresses):
        """The place ``[..., axes]`` of each address; an address below zero
        or beyond the registry has none (``-1`` on every axis)."""
        addresses = torch.as_tensor(addresses, dtype=torch.long)
        table = self._box_table(addresses.device)
        A = len(self.axes)
        if not len(table):
            return addresses.new_full((*addresses.shape, A), -1)
        lo, origin, shape = table[:, 0], table[:, 1:1 + A], table[:, 1 + A:]
        size = shape.prod(-1)
        local = addresses[..., None] - lo
        inside = (local >= 0) & (local < size)
        which = inside.long().argmax(-1)
        local = local.gather(-1, which[..., None])[..., 0]
        place, stride = [], torch.ones_like(local)
        for a in range(A):
            n = shape[which, a]
            place.append(origin[which, a] + torch.div(local, stride, rounding_mode='floor') % n)
            stride = stride * n
        place = torch.stack(place, -1)
        return torch.where(inside.any(-1)[..., None], place, -1)

    def address(self, places):
        """The address of each place ``[..., axes]``; a place in no range
        has none (``-1``)."""
        places = torch.as_tensor(places, dtype=torch.long)
        table = self._box_table(places.device)
        A = len(self.axes)
        if not len(table):
            return places.new_full(places.shape[:-1], -1)
        lo, origin, shape = table[:, 0], table[:, 1:1 + A], table[:, 1 + A:]
        local = places[..., None, :] - origin
        inside = ((local >= 0) & (local < shape)).all(-1)
        stride = torch.cumprod(F.pad(shape[:, :-1], (1, 0), value=1), -1)
        address = lo + (local * stride).sum(-1)
        which = inside.long().argmax(-1)
        found = address.gather(-1, which[..., None])[..., 0]
        return torch.where(inside.any(-1), found, -1)

    def _wires(self):
        """The fixed differentiable grid: one row of the ``.where`` wires
        of each address's place, built on its first reader.

        Pure address arithmetic uses only the encoding. A model reading the
        wires shares one gradient leaf outside its optimizer.
        """
        from util import TheDevice
        with torch.inference_mode(False), torch.no_grad():
            addresses = torch.arange(max(1, self.capacity), dtype=torch.long)
            places = self.place(addresses)
            grid = self.encoding.encode_place(places.clamp_min(0)).float()
            grid.masked_fill_((places[:, :1] < 0), 0.)
            return torch.nn.Parameter(grid.to(TheDevice.get()), requires_grad=True)

    def band(self, addresses):
        """The rows of the where wires at registry ``addresses`` (any shape);
        an address below zero makes no location claim and reads nothing."""
        if self.grid.device != addresses.device:
            self.grid.data = self.grid.data.to(addresses.device)
        rows = self.grid.index_select(0, addresses.clamp_min(0).reshape(-1).to(torch.long))
        rows = rows.reshape(*addresses.shape, self.grid.shape[-1])
        return torch.where((addresses >= 0)[..., None], rows, rows.new_zeros(()))

    def encode(self, name, indices):
        """Located percepts carry these bands, read from the where wires;
        integers are decoded on demand by the encoding."""
        return self.band(self.intervals(name, indices)[..., 0])

    def decode(self, wires):
        """The address of each row of ``.where`` wires ``[..., wires]``: each
        axis decoded to its number, the place's address (``-1`` for a place
        in no range)."""
        return self.address(self.encoding.decode_place(wires))

    def __deepcopy__(self, memo):
        from copy import deepcopy
        copied = type(self)((name, self.boxes[name][1], self.boxes[name][0], self.slices[name][0])
                            for name in self.slices)
        memo[id(self)] = copied
        copied.encoding = deepcopy(self.encoding, memo)
        copied.operations_origin = self.operations_origin
        copied._operation_where_cache = {}
        if 'grid' in self.__dict__:
            # A built grid stays built in the copy: a captured reader of the
            # copied model meets a plain attribute too.
            copied.grid = deepcopy(self.grid, memo)
        return copied

    def intervals(self, name, indices):
        start, end = self._ranges[name]
        valid = indices >= 0
        torch._assert_async((~valid | (indices < end - start)).all(),
                            'occurrence exceeds its configured where-space capacity')
        positions = indices.to(torch.int64) + start
        result = torch.stack((positions, positions + 1), -1)
        return torch.where(valid[..., None], result, -1)

    def operation_places(self, count, *, device=None):
        """Return ``[count, axes]`` subjective ``+z`` coordinates for operations.

        Operations sit along ``(0, 0, z_ops + i)`` on the subjective ``+z``
        axis beyond ``'proprioception'``, the last of the model's own ranges,
        so every operation gets a unique ``.where`` code.
        """
        n = max(0, int(count))
        origin = self.operations_origin
        if origin is None:
            z_ops = 1 + max((o[2] + sh[2] for o, sh in self.boxes.values()), default=0)
            origin = (0, 0, int(z_ops))
        A = len(self.axes)
        if n == 0:
            return torch.empty((0, A), dtype=torch.long, device=device)
        z = torch.arange(n, dtype=torch.long, device=device) + int(origin[2])
        places = z.new_zeros((n, A))
        places[:, 0] = int(origin[0])
        places[:, 1] = int(origin[1])
        places[:, 2] = z
        return places

    def operation_where_codes(self, count, *, device=None, dtype=None):
        """Return detached ``[count, WHERE_WIRES]`` quadrature codes on ``+z``."""
        n = max(0, int(count))
        dev = torch.device('cpu' if device is None else device)
        dt = torch.float32 if dtype is None else dtype
        compiling = torch.compiler.is_compiling()
        key = (n, dev.type, 0 if dev.index is None else dev.index, dt,
               self.operations_origin, int(self.encoding.maxVal))
        if not compiling:
            cached = self._operation_where_cache.get(key)
            if cached is not None:
                return cached
        if n == 0:
            width = sum(hi - lo for lo, hi in self.axes)
            codes = torch.zeros((0, width), device=dev, dtype=dt)
        else:
            places = self.operation_places(n, device=dev)
            with torch.no_grad():
                codes = self.encoding.encode_place(places).to(device=dev, dtype=dt).detach()
        if not compiling:
            self._operation_where_cache[key] = codes
        return codes

def text_extent(model):
    """How many byte addresses the text slice holds."""
    from util import TheXMLConfig
    # The lexer retains raw byte coordinates even when its downstream event
    # has fewer token/percept slots. Promotion lets a later slot begin much
    # further into those same bytes. Reserve the input's existing byte bound;
    # neither vocabulary promotion nor a batch may resize this address space.
    input_extent = max(int(model.inputSpace.outputShape[0]),
                       int(getattr(model.inputSpace.data, 'inputLength', 0) or 0))
    if model.word_brackets and not bool(TheXMLConfig.get('architecture.serialObjectMeta')):
        # A mixing serial InputSpace declares word slots, whereas occurrence
        # coordinates are byte starts. Convert the existing unit/atom bounds
        # to byte addresses; do not compare a byte offset with a word count.
        # The fixed residual-byte layout supplies the per-word bound.
        word_capacity = int(model.perceptualSpace.outputShape[0])
        part_capacity = int(TheXMLConfig.get('architecture.serialResidualPartCapacity'))
        input_extent = max(input_extent, word_capacity * part_capacity)
    return input_extent


def install_where_registry(model):
    parts = model.perceptualSpace.subspace.what
    whole = model.wholeSpace.subspace.what

    def capacity(basis):
        return int(getattr(basis, 'lexicon_capacity', getattr(basis, 'nVectors', 0)))

    input_extent = text_extent(model)
    # The numeric input is a box of its own shape: h rows of w numbers lie
    # with x the column and y the row, its addresses row by row; n places
    # of one number each lie on the first axis.
    numeric_extent = 0
    if model.inputSpace.model_type == 'numeric':
        rows, *columns = (int(n) for n in model.inputSpace.inputShape)
        width = columns[0] if columns else 1
        numeric_extent = (width, rows) if width > 1 else rows
    # The body is at the origin. Text is the positive x axis; what is the
    # model's own (the part rows, the whole rows, the live conceptual slots)
    # is the positive z axis, subjectivity; intensities are boxes off both
    # axes, at x, y and z of one or more. No two boxes share a place, so no
    # intensity is felt on either axis: that is the blind spot that keeps a
    # feeling from being taken for a letter or for the model's own.
    def line_on_z(n, z):
        return (1, 1, max(0, n)), (0, 0, z)

    conceptual = max(int(space.stm.nodes) for space in model.conceptualSpaces)
    own, z = [], 1
    for name, n in (('parts', capacity(parts)), ('wholes', capacity(whole))):
        shape, origin = line_on_z(n, z)
        own.append((name, shape, origin))
        z += max(0, n)
    felt, y = [], 1
    for name, extent in (('numeric', numeric_extent), ('scalar', 1)):
        shape = tuple(extent) if isinstance(extent, (tuple, list)) else (int(extent),)
        felt.append((name, shape, (1, y, 1)))
        y += shape[1] if len(shape) > 1 else (1 if shape[0] else 0)
    ranges = [('text', input_extent, TEXT_ORIGIN), felt[0], felt[1], *own]
    # A scene's box, where the model declares one, comes after every other
    # range, so its addresses follow theirs; it lies with the other
    # intensities, beyond them on y.
    # Leave the former STM-slot and concept-row intervals unassigned. Old
    # scene occurrences and subjective symbol codes retain their coordinates.
    from math import prod
    first = sum(prod(extent if isinstance(extent, tuple) else (extent,))
                for _, extent, _ in ranges) + conceptual
    if model.inputSpace.scene_shape:
        shape = tuple(model.inputSpace.scene_shape)
        ranges.append(('scene', shape, (1, y, 1), first))
        first += prod(shape)
    count = model._concept_owner().nVectors
    shape, origin = line_on_z(count, z + conceptual + count)
    ranges.append(('symbols', shape, origin, first + count))
    # Proprioception is the model's sense of its own activity, so it lies
    # on the subjective axis with what else is the model's own, beyond the
    # symbols; its addresses follow theirs. The operations lie beyond it.
    from Proprioception import SEATS
    shape, origin = line_on_z(SEATS, origin[2] + count)
    ranges.append(('proprioception', shape, origin))
    registry = WhereRegistry(ranges)
    # Old episodes also carry encoded places. Keep the original periods even
    # though MTM and LTM no longer consume rows in the spatial grid.
    owner = model._concept_owner()
    durable = model.symbolSpace.ltm_store
    registry.encoding.set_capacity(registry.capacity + owner.mtm.capacity +
                                   (durable.capacity if durable is not None else 0))
    own_origin, own_shape = registry.boxes['proprioception']
    registry.operations_origin = (0, 0, int(own_origin[2]) + int(own_shape[2]))
    registry.grid  # Built here, so a captured reader meets a plain attribute.
    parts.where_offset = registry.slices['parts'][0]
    whole.where_offset = registry.slices['wholes'][0]
    for basis in (parts, whole):
        if callable(getattr(basis, 'freeze_capacity', None)) and not getattr(basis, '_capacity_frozen', False):
            basis.freeze_capacity('perceptual nVectors')
    import weakref
    for space in (model.inputSpace, model.perceptualSpace, model.wholeSpace, model.symbolSpace, *model.conceptualSpaces):
        object.__setattr__(space, '_address_model', weakref.ref(model))
    object.__setattr__(model.perceptualSpace, '_where_registry', registry)
    # One owner; compatibility carriers refer to the same ladders even when
    # their content-only layout has no muxed tail. Their nWhere/nWhen stays 0.
    from Spaces import Space, SubSpace
    model.where_encoding = registry.encoding
    # The one encoder of model time; every space's when band is its code.
    from RowTime import encoder
    model.when_encoding = encoder()
    model._sentence_ticks = {}
    model._open_sentence_slot = None
    model._episode_counts = dict(written=0, anchors=0, relation_only_closings=0)
    stm = getattr(model, 'stm', None)
    if stm is not None:
        object.__setattr__(stm, '_time_owner', weakref.ref(model))
    else:
        for space in model.conceptualSpaces:
            object.__setattr__(space.stm, '_time_owner', weakref.ref(model))
    store = getattr(model, 'ltm', None) or getattr(model.symbolSpace, 'ltm_store', None)
    if store is not None:
        object.__setattr__(store, '_address_encoding', model.when_encoding)
    for module in tuple(model.modules()):
        if isinstance(module, Space):
            sub = module.subspace
            for name, enc in (('whereEncoding', model.where_encoding),
                              ('whenEncoding', model.when_encoding)):
                module._owned_encoders._modules.pop(name, None)
                object.__setattr__(sub, name, enc)
        if isinstance(module, SubSpace):
            for name, enc in (('whereEncoding', model.where_encoding),
                              ('whenEncoding', model.when_encoding)):
                module._modules.pop(name, None)
                object.__setattr__(module, name, enc)
        if callable(getattr(module, '_when_encoding', None)):
            object.__setattr__(module, '_shared_when_encoding', model.when_encoding)
    # SymbolSubSpace is a nonregistered compatibility carrier.
    for sub in (model.symbolSpace.subspace,):
        object.__setattr__(sub, 'whereEncoding', model.where_encoding)
        object.__setattr__(sub, 'whenEncoding', model.when_encoding)
    return registry
