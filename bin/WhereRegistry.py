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
            if name == 'motor' and len(entry) == 2:
                origin = (-shape[0], 0, 0)
            if len(origin) != WHERE_AXES:
                raise ValueError('a box origin has one signed coordinate per axis')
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
        self.motor_box = boxes.get('motor')
        self.motor_text = slices.get('motor')
        self.motor_intensity = slices.get('motor_intensity')
        self.motor_scene = slices.get('motor_scene', self.motor_intensity)
        self.scene_depth = boxes['scene'][1][2] if 'scene' in boxes else 1
        self.capacity = end
        from architecture import POINT_WIRES
        from Spaces import WhereEncoding
        self.encoding = WhereEncoding(nWhere=POINT_WIRES, nWhen=WHEN_WIRES,
                                      axes=WHERE_AXES, places=1).set_capacity(end)
        radius = max((max(abs(x), abs(x+n-1)) for _, o, sh in live
                      for x, n in zip(o, sh)), default=0)
        if radius >= self.encoding.maxVal // 2:
            self.encoding.set_capacity(radius)
        self.axes = tuple((a * AXIS_WIRES, (a + 1) * AXIS_WIRES) for a in range(WHERE_AXES))
        rows = [(lo, *self.boxes[name][0], *self.boxes[name][1])
                for name, (lo, hi) in self.slices.items() if hi > lo]
        self._box_rows = rows
        box_table = torch.tensor(rows, dtype=torch.long, device="cpu").reshape(len(rows), 1 + 2 * WHERE_AXES)
        self._box_table_cpu = box_table
        self.encoding.register_buffer('box_table', box_table.clone(), persistent=False)
        self.operations_origin = None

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
        device = torch.device(device)
        if device.type == 'cpu':
            return self._box_table_cpu
        table = self.encoding.box_table
        return table if table.device == device else table.to(device)

    def place(self, addresses, *, table=None):
        """The place ``[..., axes]`` of each address; an address below zero
        or beyond the registry has none (``-1`` on every axis)."""
        addresses = (addresses.to(dtype=torch.long) if torch.is_tensor(addresses)
                     else torch.as_tensor(addresses, dtype=torch.long))
        if table is None:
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
            offset = torch.div(local, stride, rounding_mode='floor') % n
            start = origin[which, a]
            # Reflected boxes enumerate from the corner nearest the body.
            place.append(start + torch.where(start + n <= 0, n - 1 - offset, offset))
            stride = stride * n
        place = torch.stack(place, -1)
        return torch.where(inside.any(-1)[..., None], place, -1)

    def address(self, places):
        """The address of each place ``[..., axes]``; a place in no range
        has none (``-1``)."""
        places = (places.to(dtype=torch.long) if torch.is_tensor(places)
                  else torch.as_tensor(places, dtype=torch.long))
        table = self._box_table(places.device)
        A = len(self.axes)
        if not len(table):
            return places.new_full(places.shape[:-1], -1)
        lo, origin, shape = table[:, 0], table[:, 1:1 + A], table[:, 1 + A:]
        local = places[..., None, :] - origin
        inside = ((local >= 0) & (local < shape)).all(-1)
        local = torch.where(origin + shape <= 0, shape - 1 - local, local)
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
            assigned = torch.zeros_like(addresses, dtype=torch.bool)
            for lo, hi in self.slices.values():
                assigned[lo:hi] = True
            grid = self.encoding.encode_place(places).float()
            grid.masked_fill_(~assigned[:, None], 0.)
            places = torch.where(assigned[:, None], places, -self.encoding.maxVal)
            # Equal coordinates have identical fixed wires on that axis.
            # Include the unassigned-address sentinel (-1) as its own class.
            result = torch.nn.Parameter(grid.to(TheDevice.get()), requires_grad=True)
            maps = []
            for axis in range(len(self.axes)):
                unique, inverse = torch.unique(places[:, axis], return_inverse=True)
                if unique.numel() * 2 >= len(grid):
                    maps.append(None)
                    continue
                representative = torch.full_like(unique, len(grid))
                representative.scatter_reduce_(0, inverse, addresses, 'amin')
                maps.append((representative.to(result.device), inverse.to(result.device)))
            self.distance_maps = tuple(maps)
            return result

    def reconstruction_maps(self, device):
        maps = self.distance_maps
        if torch.is_grad_enabled() or torch.compiler.is_compiling() or not maps:
            return maps
        from torch.utils._python_dispatch import _get_current_dispatch_mode
        mode = _get_current_dispatch_mode()
        if mode is not None and not getattr(mode, 'observes_transfers', False):
            return maps
        columns = [x for pair in maps if pair is not None for x in pair]
        if all(x.device == device for x in columns) or any(x.is_inference() for x in columns):
            return maps
        key = (device, id(maps), tuple((id(x), x._version) for x in columns))
        entry = self.__dict__.get('_map_copy')
        if entry is None or entry[0] != key:
            copy = tuple(None if pair is None else tuple(x.to(device) for x in pair) for pair in maps)
            entry = self._map_copy = (key, copy)
        return entry[1]

    def grid_on(self, device):
        # A Page records transfers lazily. Rebinding Parameter.data here
        # installs unmaterialized storage as a new, unrelated input port.
        # Keep the registered leaf and its distance maps on their owner.
        grid = self.grid
        if grid.device != device:
            # The grid is fixed between version changes. A host-side
            # reader must not drain the accelerator for every address.
            if torch.is_grad_enabled() or torch.compiler.is_compiling():
                grid = grid.to(device, non_blocking=True)
            else:
                from torch.utils._python_dispatch import _get_current_dispatch_mode
                mode = _get_current_dispatch_mode()
                if (mode is not None and not getattr(mode, 'observes_transfers', False)) or grid.is_inference():
                    grid = grid.to(device, non_blocking=True)
                else:
                    key = (id(grid), grid._version, device, grid.dtype)
                    entry = self.__dict__.get('_point_copy')
                    if entry is None or entry[0] != key:
                        # Device-to-host consumers require a completed copy.
                        copy = grid.to(device, non_blocking=device.type != 'cpu')
                        entry = self._point_copy = (key, copy)
                    grid = entry[1]
        return grid

    def point_band(self, addresses, *, audit=None):
        """The single-corner ``POINT_WIRES`` rows at registry ``addresses``;
        an address below zero makes no location claim and reads nothing."""
        grid = self.grid_on(addresses.device)
        index = addresses.clamp_min(0).reshape(-1)
        if index.dtype != torch.long:
            index = index.long()
        rows = grid.index_select(0, index)
        if audit is not None:
            audit(endpoint_addresses=addresses, index_select=rows)
        rows = rows.reshape(*addresses.shape, self.grid.shape[-1])
        return torch.where((addresses >= 0)[..., None], rows, rows.new_zeros(()))

    def span_band(self, spans):
        """The 2-place ``WHERE_WIRES`` rows for half-open ``[..., 2]`` spans
        ``[start, stop)``: start corner followed by inclusive end corner
        ``max(start, stop - 1)``. Invalid spans read zero."""
        start, stop = spans.unbind(-1)
        valid = (start >= 0) & (stop > start)
        lo = torch.where(valid, start, -1)
        hi = torch.where(valid, torch.maximum(start, stop - 1), -1)
        # A single grid gather keeps the start/end pair contiguous through
        # the resident opening, including repeated and invalid addresses.
        return self.point_band(torch.stack((lo, hi), -1)).flatten(-2)

    def box_band(self, min_place, max_place):
        """Both signed corners of a spatial region."""
        corners = torch.stack((min_place, max_place), -2)
        valid = (self.address(corners) >= 0).all(-1)
        return torch.where(valid[..., None], self.encoding.encode_region(corners).to(self.grid), 0.)

    def band(self, addresses):
        """The 2-place ``WHERE_WIRES`` rows for point registry ``addresses``
        (zero-extent region ``[a, a]``); negative addresses read zero."""
        point = self.point_band(addresses)
        return torch.cat((point, point), -1)

    def encode(self, name, indices):
        """Located percepts carry 2-place ``WHERE_WIRES`` bands for unit spans
        ``[i, i + 1)`` within range ``name``."""
        return self.span_band(self.intervals(name, indices))

    def encode_span(self, name, spans):
        """Located percepts carry 2-place ``WHERE_WIRES`` bands for half-open
        offset spans ``[start, stop)`` within range ``name``."""
        lo, hi = self._ranges[name]
        start, stop = spans.unbind(-1)
        valid = (start >= 0) & (stop > start)
        torch._assert_async((~valid | ((start < hi - lo) & (stop <= hi - lo))).all(),
                            'occurrence span exceeds its configured where-space capacity')
        shifted = torch.stack((start.to(torch.int64) + lo, stop.to(torch.int64) + lo), -1)
        return self.span_band(torch.where(valid[..., None], shifted, -1))

    def motor_grid(self, capacity, *, intensity=False):
        """Stamp a bounded action canvas, independent of the document size.

        A spatial effector shares the canvas with text. Sample its reflected
        grid across the whole scene, always reserving the scalar origin.
        """
        return self.band(self.motor_addresses(capacity, intensity=intensity, device=self.grid.device))

    def motor_text_count(self, capacity, *, intensity=False):
        """Number of leading ``motor`` text slots in ``motor_addresses``."""
        lo, hi = self.motor_text
        if not intensity:
            return min(capacity, hi - lo)
        scalar, _ = self.motor_intensity
        _, last = self.motor_scene
        available = last - scalar
        spatial = min(max(1, capacity // 2, capacity - (hi - lo)), available)
        return min(hi - lo, capacity - spatial)

    def motor_addresses(self, capacity, *, intensity=False, device='cpu'):
        """Fixed stamp addresses, also usable for host-side Pi definitions."""
        lo, hi = self.motor_text
        def offsets(n):
            return torch.arange(n, device=device)
        text = self.motor_text_count(capacity, intensity=intensity)
        if not intensity:
            return lo + offsets(text)
        scalar, _ = self.motor_intensity
        _, last = self.motor_scene
        available = last - scalar
        spatial = capacity - text
        # Start at the scalar origin and spread the other addresses across
        # both spatial ranges. Integer arithmetic preserves large addresses.
        pixels = scalar + offsets(spatial) * (available-1) // max(1, spatial-1)
        return torch.cat((lo + offsets(text), pixels))

    def is_motor(self, wires):
        """The signed first axis partitions action from sensory and bodily places."""
        from architecture import AXIS_WIRES
        return self.encoding.decode_index(wires[..., :AXIS_WIRES].float()) < 0

    def decode(self, wires):
        """The start address of each row of ``POINT_WIRES`` or 2-place
        ``WHERE_WIRES`` wires (``-1`` for a place in no range)."""
        return torch.where(wires.ne(0).any(-1), self.address(self.encoding.decode_place(wires)), -1)

    def decode_span(self, wires):
        """Half-open ``[..., 2]`` ``[start, end + 1)`` addresses decoded from
        2-place ``WHERE_WIRES`` (or single-point ``POINT_WIRES``) wires. Silent or
        out-of-range wires decode to ``[-1, -1]``."""
        corners = self.encoding.decode_span_places(wires)
        lo = self.address(corners[..., 0, :])
        hi = self.address(corners[..., 1, :])
        live = wires.ne(0).any(-1) & (lo >= 0) & (hi >= lo)
        return torch.where(live[..., None], torch.stack((lo, hi + 1), -1), -1)

    def __deepcopy__(self, memo):
        from copy import deepcopy
        copied = type(self)((name, self.boxes[name][1], self.boxes[name][0], self.slices[name][0])
                            for name in self.slices)
        memo[id(self)] = copied
        copied.encoding = deepcopy(self.encoding, memo)
        copied.operations_origin = self.operations_origin
        if 'grid' in self.__dict__:
            # A built grid stays built in the copy: a captured reader of the
            # copied model meets a plain attribute too.
            copied.grid = deepcopy(self.grid, memo)
            copied.distance_maps = deepcopy(getattr(self, 'distance_maps', None), memo)
        return copied

    def intervals(self, name, indices):
        start, end = self._ranges[name]
        valid = indices >= 0
        torch._assert_async((~valid | (indices < end - start)).all(),
                            'occurrence exceeds its configured where-space capacity')
        positions = indices.to(torch.int64) + start
        # Metal Inductor can lower stack to float masked loads when
        # fused with the grid lookup. Keep both endpoint indices integral.
        result = positions[..., None] + torch.arange(2, device=positions.device)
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
    whole = model.propertySpace.subspace.what if model.propertySpace is not None else None

    def capacity(basis):
        if basis is None:
            return 0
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
    # Structural wholes share PartSpace's inventory, with a distinct role address.
    upper = whole if whole is not None else parts
    for name, n in (('parts', capacity(parts)), ('wholes', capacity(upper))):
        shape, origin = line_on_z(n, z)
        own.append((name, shape, origin))
        z += max(0, n)
    # One intensity modality (Alec, 2026-12-27): a scalar is a scene of one
    # pixel. A model that declares no box has a scene of one place, where
    # the value beside the words was felt. A declared box comes after every
    # other range; the one place before it is then left unassigned, so each
    # range keeps the addresses and the box it had.
    declared = tuple(model.inputSpace.scene_shape)
    numeric = tuple(numeric_extent) if isinstance(numeric_extent, (tuple, list)) else (int(numeric_extent),)
    y = 1 + (numeric[1] if len(numeric) > 1 else (1 if numeric[0] else 0))
    from math import prod
    ranges = [('text', input_extent, TEXT_ORIGIN), ('numeric', numeric, (1, 1, 1))]
    after = input_extent + prod(numeric) + 1
    if not declared:
        ranges.append(('scene', (1,), (1, y, 1)))
    y += 1
    ranges.extend((name, shape, origin, at) for (name, shape, origin), at in
                  zip(own, (after, after + prod(own[0][1]))))
    # Leave the former STM-slot and concept-row intervals unassigned. Old
    # scene occurrences and subjective symbol codes retain their coordinates.
    first = after + sum(prod(shape) for _, shape, _ in own) + conceptual
    if declared:
        ranges.append(('scene', declared, (1, y, 1), first))
        first += prod(declared)
    count = model._concept_owner().nVectors
    shape, origin = line_on_z(count, z + conceptual + count)
    ranges.append(('symbols', shape, origin, first + count))
    # Proprioception is the model's sense of its own activity, so it lies
    # on the subjective axis with what else is the model's own, beyond the
    # symbols; its addresses follow theirs. The operations lie beyond it.
    from Proprioception import SEATS
    shape, origin = line_on_z(max(SEATS, getattr(model._concept_owner(), 'proprioceptive_rows', 0)), origin[2] + count)
    ranges.append(('proprioception', shape, origin))
    # The lower corner bounds each box. Address order starts at its
    # reflected near corner, so corresponding sensor and effector offsets agree.
    ranges.append(('motor', input_extent, (-input_extent, 0, 0)))
    intensity = numeric if prod(numeric) else (1,)
    dimensions = intensity + (1,) * (3 - len(intensity))
    ranges.append(('motor_intensity', dimensions, tuple(-n for n in dimensions)))
    if declared or prod(numeric):
        _, extent, start, *_ = next(entry for entry in ranges if entry[0] == 'scene')
        dimensions = extent + (1,) * (3 - len(extent))
        ranges.append(('motor_scene', dimensions, tuple(1-x-n for x, n in zip(start, dimensions))))
    registry = WhereRegistry(ranges)
    # Keep the allocation for stored episode coordinates on the signed ladder.
    owner = model._concept_owner()
    durable = model.symbolSpace.ltm_store
    registry.encoding.set_capacity(max(registry.capacity, registry.motor_text[0] + owner.mtm.capacity +
                                       (durable.capacity if durable is not None else 0)))
    registry.operations_origin = (0, 0, origin[2] + shape[2])
    registry.grid  # Built here, so a captured reader meets a plain attribute.
    parts.where_offset = registry.slices['parts'][0]
    if whole is not None:
        whole.where_offset = registry.slices['wholes'][0]
    for basis in (parts, whole):
        if callable(getattr(basis, 'freeze_capacity', None)) and not getattr(basis, '_capacity_frozen', False):
            basis.freeze_capacity('perceptual nVectors')
    import weakref
    for space in (model.inputSpace, model.perceptualSpace, model.propertySpace, model.symbolSpace, *model.conceptualSpaces):
        if space is not None:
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
