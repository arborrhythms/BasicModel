"""Order-zero evidence to native activity, without a position-by-vocabulary slab."""
from dataclasses import dataclass
import math

import torch
from BasicPercepts import form_geometry
from RoundTensors import row_table, index_range
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class NativeActivity:
    """Sufficient statistics of sparse native activity for both readouts."""
    rows: torch.Tensor
    strength: torch.Tensor
    percepts: torch.Tensor
    # The pasted amount of each byte at each place ``[B, position, 256]``,
    # graded: what the reconstruction's two costs read (:func:`cost`).
    amounts: torch.Tensor | None = None


class NativeDecode(nn.Module):
    """Fixed native spellings and position addresses, filled on admission."""
    def __init__(self, capacity, positions, chunk_width):
        super().__init__()
        if min(capacity, positions, chunk_width) <= 0:
            raise ValueError('native decode requires positive construction bounds')
        self.register_buffer('spellings', torch.zeros(capacity, chunk_width, dtype=torch.uint8), persistent=False)
        self.register_buffer('lengths', torch.zeros(capacity, dtype=torch.long), persistent=False)
        self.register_buffer('positions', torch.arange(positions + 1), persistent=False)
        self._table = None
        self._admitted = 0

    @torch.no_grad()
    def sync(self, table):
        if self._table is not table:
            self._table, self._admitted = table, 0
            self.lengths.zero_()
            self.spellings.zero_()
        start, stop = self._admitted, len(table)
        if stop > start:
            # Stage a single contiguous batch on the host. Copying every
            # spelling and scalar length separately serializes admission.
            runs = table[start:stop]
            width = self.spellings.shape[1]
            sizes = list(map(len, runs))
            if stop > len(self.lengths) or max(sizes) > width:
                raise OverflowError('native spelling exceeds decoder construction capacity')
            if torch.compiler.is_compiling():
                # A captured caller (stage_analysis_spans under fullgraph)
                # cannot trace bytearray.join; the table is a constant there.
                block = torch.tensor([[*raw, *(0,) * (width - len(raw))] for raw in runs], dtype=torch.uint8)
            else:
                packed = bytearray().join(raw.ljust(width, b'\0') for raw in runs)
                block = torch.frombuffer(packed, dtype=torch.uint8).reshape(len(runs), width)
            self.spellings[start:stop].copy_(block, non_blocking=True)
            self.lengths[start:stop].copy_(torch.tensor(sizes, device='cpu'), non_blocking=True)
        self._admitted = len(table)

    def forward(self, rows, strength):
        from Meaning import require_sentence_tensor
        # This integer walk has no differentiable outputs. A no_grad wrapper
        # would put mode switches in the graph that a failed assert can bypass.
        B, W = rows.shape
        if W >= len(self.positions):
            raise OverflowError('native activity exceeds decoder position capacity')
        require_sentence_tensor(torch.isfinite(strength).all(),
                                'radix activity contains NaN/Inf', RuntimeError)
        pos = self.positions[:W + 1].expand(B, -1)
        length = torch.where(strength > 0, self.lengths[rows], 0)
        # The old greedy walk follows p -> p + max(1, spelling_length).
        # Pointer doubling finds the positions reachable from zero in log W
        # tensor steps, with no host loop over batches, bytes or native rows.
        jump = torch.cat(((pos[:, :W] + length.clamp_min(1)).clamp_max(W), pos[:, W:]), 1)
        origin = pos.clone()
        for _ in range(max(1, math.ceil(math.log2(W + 1)))):
            origin = origin.scatter_reduce(1, jump, origin, reduce='amin', include_self=True)
            jump = jump.gather(1, jump)
        starts = torch.where(origin[:, :W] == 0, pos[:, :W], 0).cummax(1).values
        offset = pos[:, :W] - starts
        selected = rows.gather(1, starts)
        valid = offset < length.gather(1, starts)
        return torch.where(valid, self.spellings[selected, offset.clamp_max(self.spellings.shape[1] - 1)], 0).long()


def assemble_parts(parts, starts, width):
    """Extend each assembly with its most-overlapping compatible next occurrence.

    Parts are ordered witnesses [rows, occurrences, bytes], padded with -1.
    Starts are relative to the predicted percept. A gap or a conflict can
    leave an incomplete spelling. Empty bytes are never filled from the input.
    """
    count, occurrences, length = parts.shape
    assembled = parts.new_full((count, width), -1)
    if not occurrences or not width or not length:
        return assembled
    offset = torch.arange(length, device=parts.device)
    position = starts[..., None] + offset
    valid = parts >= 0
    stop = starts + valid.sum(-1)
    frontier = starts.new_zeros(count)
    place = torch.arange(width, device=parts.device)
    batch = torch.arange(count, device=parts.device)
    for _ in range(occurrences):
        old = assembled[batch[:, None, None], position.clamp(0, width - 1)]
        shared = valid & (position < frontier[:, None, None])
        agrees = (~shared | (old == parts)).all(-1)
        grows = (starts >= 0) & (starts <= frontier[:, None]) & (stop > frontier[:, None]) & (stop <= width)
        eligible = grows & agrees
        overlap = torch.where(eligible, frontier[:, None] - starts, -1)
        next_part = overlap.argmax(1)
        end = torch.where(eligible.any(1), stop[batch, next_part], frontier)
        inside = (place >= frontier[:, None]) & (place < end[:, None])
        at = (place - starts[batch, next_part, None]).clamp(0, length - 1)
        assembled = torch.where(inside, parts[batch, next_part].gather(1, at), assembled)
        frontier = end
    return assembled


def concatenate_parts(parts, width):
    """Decode ordered native parts, preserving repeated elements and byte zero."""
    valid = parts >= 0
    lengths = valid.long().sum(-1)
    starts = lengths.cumsum(1) - lengths
    positions = starts[..., None] + torch.arange(parts.shape[-1], device=parts.device)
    target = torch.where(valid, positions.clamp_max(width), width).flatten(1)
    result = parts.new_full((parts.shape[0], width + 1), -1)
    return result.scatter_reduce(1, target, parts.flatten(1), 'amax')[:, :width]


def _padded_bytes(words, width, device):
    """One host construction and transfer, including empty and NUL bytes."""
    rows = [list(word) + [-1] * (width - len(word)) for word in words]
    return torch.tensor(rows, dtype=torch.long, device='cpu').reshape(len(rows), width).to(
        device, non_blocking=True)


def _assemble_definitions(definitions, width, device):
    occurrences = max(map(len, definitions))
    length = max((len(part) for group in definitions for part, _ in group), default=0)
    pieces, starts = [], []
    contiguous = True
    for group in definitions:
        end = 0
        offsets = []
        for part, start in group:
            contiguous &= start == end and start + len(part) <= width
            end = start + len(part)
            pieces.append(part)
            offsets.append(start)
        missing = occurrences - len(group)
        pieces.extend([b''] * missing)
        starts.append(offsets + [-1] * missing)
    parts = _padded_bytes(pieces, length, device).view(len(definitions), occurrences, length)
    if contiguous:
        return concatenate_parts(parts, width)
    # Old checkpoints may carry overlapping, explicitly located witnesses.
    return assemble_parts(parts, torch.tensor(starts, dtype=torch.long, device=device), width)


def spelling(basic, row):
    """Host inspection of the bytes reconstructed from a basic percept's definition."""
    width, raw, children = form_geometry(basic, row)
    if children is None:
        return raw
    result = _assemble_definitions([children], width, 'cpu')[0]
    return bytes(result[result >= 0].tolist())


def _witnessed_form(raw, children):
    """Static spelling key for the containment index, before tensor projection.

    Like assemble_parts, prefer the earliest compatible start at each
    frontier, keeping witness order on ties. Never substitute a row's name
    for a missing or conflicting part.
    """
    if children is None:
        return raw
    form = b''
    for part, start in sorted(children, key=lambda child: child[1]):
        if start > len(form):
            break
        overlap = len(form) - start
        if overlap < len(part) and form[start:] == part[:overlap]:
            form += part[overlap:]
    return form


def _spelling_inventory(basic):
    """Spelled percepts, byte projections and the admitted forms inside each."""
    identity = getattr(basic.native, 'identity', None)
    key = (basic.revision, len(basic.index), None if identity is None else identity.revision,
           basic.value_codes.device)
    held = basic.__dict__.get('_reconstruction_codebook')
    if held is not None and held[0] == key:
        return held[1]
    rows, definitions = [], []
    retired = getattr(basic, '_retired_ephemeral_rows', ())
    for row in range(len(basic.index)):
        if row in basic.place_rows or row in basic.conjunctions or row in retired or basic.is_value(row):
            continue
        width, raw, children = form_geometry(basic, row)
        if width:
            rows.append(row)
            definitions.append((width, raw, children))
    width = max((length for length, _, _ in definitions), default=1)
    nested, seats = [], []
    for n, (_, raw, children) in enumerate(definitions):
        if children is not None:
            seats.append(n)
            nested.append(children)
    device = basic.value_codes.device
    # Nested definitions are assembled directly into their device seats.
    # The substring index below uses the original spelling witnesses.
    table = _padded_bytes((raw if children is None else b'' for _, raw, children in definitions),
                          width, device)
    if nested:
        table = table.index_copy(0, torch.tensor(seats, device=device), _assemble_definitions(nested, width, device))
    # The forward read pools each admitted part once within the extent of
    # a reading. A reconstructed whole can therefore carry both its own
    # code and the codes of the percepts lying inside it.
    by_form = {}
    forms = []
    for n, (_, raw, children) in enumerate(definitions):
        raw = _witnessed_form(raw, children)
        forms.append(raw)
        if raw:
            by_form.setdefault(raw, []).append(rows[n])
    widths = sorted({len(raw) for raw in by_form})
    wholes, parts = [], []
    for n, raw in enumerate(forms):
        witnessed = set()
        for size in widths:
            if size >= len(raw):
                break
            for at in range(len(raw) - size + 1):
                witnessed.update(by_form.get(raw[at:at + size], ()))
        for part in sorted(witnessed):
            wholes.append(n)
            parts.append(part)
    pull = torch.tensor([wholes, parts], dtype=torch.long, device="cpu").to(
        device, non_blocking=True).unbind(0)
    result = (rows, table, pull)
    basic.__dict__['_reconstruction_codebook'] = (key, result)
    return result


def prepare_spellings(basic):
    """Spell the inventory on the host, so a captured inverse only reads it."""
    _spelling_inventory(basic)


def codebook(basic):
    """Each predicted percept's byte projection."""
    rows, table, _ = _spelling_inventory(basic)
    return rows, table


def byte_rows(radix):
    """Each byte's row of the percept store ``[256]`` (``-1`` where none)."""
    if hasattr(radix, 'byte_rows'):
        return radix.byte_rows()
    return torch.tensor([-1 if (row := radix.get_id(bytes([v]))) is None else row for v in range(256)])


#: The window hash of :func:`forms_in`: a polynomial in the bytes, modulo a
#: number small enough that ``h * base`` stays inside an int64.
HASH_BASE, HASH_MODULUS = 257, (1 << 53) - 111


def store_forms(radix, device=None):
    """The percept store's forms of two bytes or more: their rows ``[F]``,
    spellings ``[F, L]`` (``-1`` past a form's length), and for each length
    the forms of that length ``(length, window hashes sorted, their
    forms)``. Kept until a form is added."""
    table = radix.inverse_table
    device = torch.device('cpu') if device is None else torch.device(device)
    held = radix.__dict__.get('_multi_byte_forms')
    if held is not None and held[0] is table and held[1:3] == (len(table), device):
        return held[3]
    found = [(row, raw) for row, raw in enumerate(table) if len(raw) > 1]
    forms = index_spellings(found, device)
    radix.__dict__['_multi_byte_forms'] = (table, len(table), device, forms)
    return forms


def index_spellings(found, device):
    """Index (address, bytes) pairs by length, preserving every hash collision."""
    length = max((len(raw) for _, raw in found), default=1)
    spellings = _padded_bytes((raw for _, raw in found), length, device)
    by_length = {}
    for n, (_, raw) in enumerate(found):
        h = 0
        for byte in raw:
            h = (h * HASH_BASE + byte + 1) % HASH_MODULUS
        by_length.setdefault(len(raw), {}).setdefault(h, []).append(n)
    # Transfer the hash directory once. Buckets are views into this packet.
    packet = [row for row, _ in found]
    descriptors = []
    for size, by_hash in sorted(by_length.items()):
        # Most hashes have just one candidate. Keep colliding candidates
        # in additional tables so every exact occurrence survives the lookup.
        buckets = []
        for key, candidates in sorted(by_hash.items()):
            for tie, n in enumerate(candidates):
                if tie == len(buckets):
                    buckets.append(([], []))
                buckets[tie][0].append(key)
                buckets[tie][1].append(n)
        for keys, indices in buckets:
            descriptors.append((size, len(packet), len(keys)))
            packet.extend(keys)
            packet.extend(indices)
    packed = torch.tensor(packet, dtype=torch.long, device='cpu').to(device, non_blocking=True)
    groups = [(size, packed[i:i+n], packed[i+n:i+2*n]) for size, i, n in descriptors]
    return packed[:len(found)], spellings, groups


def _window_hits(raw, valid, spellings, groups):
    """Yield each length's candidate rows and exact matches at their starts."""
    B, width = raw.shape
    h = raw.new_zeros(B, width, dtype=torch.long)
    ok = torch.ones_like(valid)
    done = 0
    for size, keys, indices in groups:
        if size > width:
            break
        for length in range(done + 1, size + 1):
            stop = width + 1 - length
            h = (h[:, :stop] * HASH_BASE + raw[:, length - 1:] + 1) % HASH_MODULUS
            ok = ok[:, :stop] & valid[:, length - 1:]
        done = size
        at = torch.searchsorted(keys, h.contiguous()).clamp_max(len(keys) - 1)
        rows = indices[at]
        same = (raw.unfold(1, size, 1) == spellings[rows, :size]).all(-1)
        match = ok & (keys[at] == h) & same
        yield size, rows, match


def form_presence(raw, valid, spellings, groups):
    """Find every attested run in the visible bytes with fixed-shape device reads."""
    present = raw.new_zeros(len(spellings), dtype=torch.int32)
    for _, rows, match in _window_hits(raw, valid, spellings, groups):
        present = present.scatter_reduce(0, rows.flatten(), match.flatten().int(), reduce='amax')
    return present.bool()


def forms_in(radix, raw, valid):
    """The store's forms of two bytes or more present in the bytes ``raw``
    ``[B, P]`` where ``valid``, anywhere in the batch: their rows ``[F]`` and
    spellings ``[F, L]`` (``-1`` past a form's length). Each window of each
    form length is hashed and looked up among the forms of that length; a
    hit is checked byte by byte."""
    rows, spellings, groups = store_forms(radix, raw.device)
    device = raw.device
    if not len(rows):
        return rows.to(device), spellings[:, :0].to(device)
    spellings = spellings.to(device)
    present = form_presence(raw.long(), valid, spellings, groups)
    kept = present.nonzero()[:, 0]
    spelled = spellings[kept]
    width = int((spelled >= 0).sum(-1).max()) if len(kept) else 0
    return rows.to(device)[kept], spelled[:, :width]


def sentence_forms(radix, raw, valid, *, with_cover=False, forms=None):
    """Observed forms, optionally with their multiplicity at every target byte."""
    rows, spellings, groups = store_forms(radix, raw.device) if forms is None else forms
    # At each length and hash tie a visible window names at most one row.
    # This bounds the gather even when the inventory contains many more rows
    # than there are possible substrings in this presentation.
    capacity = min(len(rows), sum(min(len(keys), raw.shape[0] * (raw.shape[1] - size + 1))
                                  for size, keys, _ in groups if size <= raw.shape[1]))
    if not capacity:
        bank = rows[:0], spellings[:0, :0], rows[:0].bool()
        return (*bank, raw.new_empty(len(raw), raw.shape[1], 0)) if with_cover else bank
    hits = _window_hits(raw, valid, spellings, groups)
    if with_cover:
        hits = tuple(hits)
    found = raw.new_zeros(len(rows), dtype=torch.int32)
    for _, candidates, match in hits:
        found.scatter_reduce_(0, candidates.flatten(), match.flatten().int(), reduce='amax')
    found = found.bool()
    # Preserve inventory order for the summation and put unused seats last.
    order = torch.arange(len(rows), device=raw.device)
    selected = torch.topk(torch.where(found, order, order + len(rows)),
                          capacity, largest=False, sorted=True).indices
    length = max(size for size, _, _ in groups if size <= raw.shape[1])
    bank = rows[selected], spellings[selected, :length], found[selected]
    if not with_cover:
        return bank
    # A matching window adds one to each cell of its extent. Accumulate
    # starts and ends, so overlapping matches of the same form count twice.
    seats = torch.zeros_like(order).scatter_(0, selected, order[:capacity])
    stride = raw.shape[1] + 1
    edges = raw.new_zeros(len(raw), capacity * stride, dtype=torch.int32)
    for size, candidates, match in hits:
        offset = torch.arange(candidates.shape[1], device=raw.device)
        start = seats[candidates] * stride + offset
        edges.scatter_add_(1, start, match.int())
        edges.scatter_add_(1, start + size, -match.int())
    cover = edges.reshape(len(raw), capacity, stride).long().cumsum(-1)[..., :-1].transpose(1, 2)
    return *bank, cover


def _form_cover(padded, spellings, positions):
    """Gather one block of forms, then fold consecutive bytes in source order."""
    count, size = spellings.shape
    batch, _, width = padded.shape
    present = (spellings >= 0).T[..., None]
    # One indexed read for the shorter runs that fit the workspace.
    # For a single very long run use the same product one offset at a time.
    if batch * count * size * width <= 1 << 22:
        taken = padded.index_select(1, spellings.clamp_min(0).T.reshape(-1))
        taken = taken.reshape(batch, size, count, width)
        # The gather owns this workspace. In an eager drain the first plane
        # doubles as the running product, without another full mask result.
        reuse = not torch.is_grad_enabled() and not torch.compiler.is_compiling()
        if reuse:
            taken.masked_fill_(~present, 1.)
        else:
            taken = torch.where(present, taken, 1.)
        presence = taken[:, 0, :, :positions]
        for offset in range(1, size):
            term = taken[:, offset, :, offset:offset + positions]
            if reuse:
                presence.mul_(term)
            else:
                presence = presence * term
    else:
        presence = padded.new_ones(batch, count, positions)
        for offset in range(size):
            values = padded[:, :, offset:offset + positions].index_select(1, spellings[:, offset].clamp_min(0))
            presence = presence * torch.where(present[offset], values, 1.)
    cover = presence.clone()
    for offset in range(1, min(size, positions)):
        cover[..., offset:] += presence[..., :positions - offset] * present[offset]
    return cover


def _metal_form_cover(amounts, spellings):
    """Detached float32 byte reconstruction, with a bounded start buffer."""
    from MetalNumerics import shader
    kernels = shader('form_cover')
    batch, positions, _ = amounts.shape
    forms, length = spellings.shape
    out = amounts.new_empty(batch, forms, positions)
    if not out.numel():
        return out
    # The full cover is needed by the original ordered matrix product.
    # Tile only the temporary, keeping batches contiguous for the shader.
    step = max(1, (1 << 22) // (forms * positions))
    rows = spellings.contiguous()
    for block, cover in zip(amounts.split(step), out.split(step), strict=True):
        starts = torch.empty_like(cover)
        grid = [positions, forms, len(block)]
        kernels.form_starts(starts, block.contiguous(), rows, length, threads=grid)
        kernels.form_extent(cover, starts, rows, length, threads=grid)
    return out


def content(amounts, byte_codes, spellings, form_codes):
    """The content at each place of graded bytes ``amounts`` ``[B, P, 256]``
    (§19.135, 4): the ``.what`` codes ``byte_codes`` ``[256, what]`` of the
    bytes there, and the code ``form_codes`` ``[F, what]`` of each form
    ``spellings`` ``[F, L]`` present there, at each place of its extent. A
    form's presence at a start is the product of the amounts of its bytes at
    their places, so it is graded and takes a gradient; on bytes read
    (amounts of zero and one) it is one where the form is spelled and zero
    elsewhere. Returns ``[B, P, what]``."""
    out = amounts @ byte_codes
    Fn, L = spellings.shape
    if not Fn:
        return out
    B, P, _ = amounts.shape
    if (not torch.compiler.is_compiling() and not torch.is_grad_enabled()
            and amounts.device.type == 'mps' and amounts.dtype == torch.float32
            and amounts.shape[-1] == 256 and spellings.dtype == torch.long):
        cover = _metal_form_cover(amounts, spellings)
        return out + cover.transpose(1, 2) @ form_codes
    # Places last so an offset reads its own contiguous slice. Keep the
    # vocabulary summation in its original order, even across work blocks.
    # Pad directly into the byte-major layout instead of keeping two
    # address-sized pages during the transpose.
    padded = F.pad(amounts.transpose(1, 2), (0, L)).contiguous()
    if torch.compiler.is_compiling():
        cover = _form_cover(padded, spellings, P)
    else:
        step = max(1, (1 << 22) // max(1, B * L * (P + L)))
        if step >= Fn:
            cover = _form_cover(padded, spellings, P)
        else:
            from torch.utils.checkpoint import checkpoint
            blocks = []
            for forms in spellings.split(step):
                if padded.requires_grad and torch.is_grad_enabled():
                    blocks.append(checkpoint(_form_cover, padded, forms, P,
                                             use_reentrant=False, preserve_rng_state=False))
                else:
                    blocks.append(_form_cover(padded, forms, P))
            cover = torch.cat(blocks, 1)
            del blocks
    del padded
    return out + cover.transpose(1, 2) @ form_codes


def where_match(wires, grid, axes, sharpness, *, tiled=False, tile_elements=None, distance_maps=None, text_range=None):
    """Each leaf's match ``[..., addresses]`` of its ``.where`` wires against
    the grid's rows, axis by axis (each a slice of the wires), by distance:
    a softmax of the summed distances over the three axes."""
    if wires.shape[-1] == 2 * grid.shape[-1]:
        wires = wires[..., :grid.shape[-1]]
    # Only the fixed registry has these equivalence classes. Keep the
    # original full grid for independent per-address gradients. Restore the
    # distances before summation, softmax and tie breaking (including gaps).
    compact = None
    if distance_maps is not None and not torch.is_grad_enabled():
        compact = []
        for (lo, hi), mapping in zip(axes, distance_maps, strict=True):
            points = grid[:, lo:hi]
            inverse = None
            if mapping is not None:
                ids, inverse = mapping
                points = points.index_select(0, ids.to(grid.device))
                inverse = inverse.to(grid.device)
            compact.append((lo, hi, points, inverse))

    def distances(rows, points):
        if compact is not None:
            total = None
            for lo, hi, axis, inverse in compact:
                d = (rows[..., None, lo:hi] - axis).norm(dim=-1)
                term = d if inverse is None else d.index_select(-1, inverse)
                # These norm pages belong only to this no-grad tile. Consume
                # the axes in order without allocating another full sum.
                if total is None:
                    total = term
                else:
                    total.add_(term)
                del term, d
            return total
        return sum((rows[..., None, lo:hi] - points[:, lo:hi]).norm(dim=-1) for lo, hi in axes)

    if text_range is not None:
        # Softmax and ties still include all address spaces. Only text survives
        # the drain, so never allocate the full batch by inventory result.
        # Only one axis difference is live at once. Budget for the largest
        # compressed difference and its norm plus four full address vectors
        # (accumulator, restored term, sum and softmax). Explicit diagnostic
        # tile sizes still use the original full-grid convention.
        scratch = None
        if compact and tile_elements is None:
            scratch = 4 * len(grid) + max((hi - lo + 1) * len(axis)
                                          for lo, hi, axis, _ in compact)
        return _where_tiles(wires, grid, distances, sharpness, tile_elements or 1 << 21,
                            text_range=text_range, scratch=scratch)
    if (tiled and not torch.compiler.is_compiling() and not torch.is_grad_enabled()
            and (tile_elements is not None or wires.numel() * len(grid) > 1 << 24)):
        # Keep the full address axis and the exact same softmax in each
        # row. Bound both the difference and norm scratch during drain.
        return _where_tiles(wires, grid, distances, sharpness, tile_elements or 1 << 23)
    if (not torch.compiler.is_compiling() and torch.is_grad_enabled()
            and (wires.requires_grad or grid.requires_grad)
            and wires.numel() * len(grid) > 1 << 24):
        # Only the distances are needed by softmax. Recompute a bounded
        # part of the wire x grid difference when its adjoint is needed.
        from torch.utils.checkpoint import checkpoint
        from HostReads import checkpoint_context
        tile = max(1, (1 << 23) // wires.numel())
        distance = torch.cat([checkpoint(distances, wires, points, use_reentrant=False,
                                         preserve_rng_state=False, context_fn=checkpoint_context)
                              for points in grid.split(tile)], -1)
    else:
        distance = distances(wires, grid)
    return torch.softmax(-sharpness * distance, -1)


def _where_tiles(wires, grid, distances, sharpness, elements=1 << 21, *, text_range=None, scratch=None):
    rows = wires.reshape(-1, wires.shape[-1])
    lo, hi = text_range if text_range is not None else (0, len(grid))
    step = max(1, elements // (scratch or rows.size(1) * len(grid)))
    result = grid.new_empty(len(rows), hi - lo, dtype=torch.promote_types(wires.dtype, grid.dtype))
    for offset in range(0, len(rows), step):
        tile = rows[offset:offset+step]
        reuse = not torch.is_grad_enabled() and text_range is not None
        delta = distances(tile, grid)
        probabilities = torch.softmax(delta.mul_(-sharpness) if reuse else -sharpness * delta, -1)
        del delta
        if text_range is not None:
            nearest = probabilities.argmax(-1)
            keep = tile.ne(0).any(-1) & (nearest >= lo) & (nearest < hi)
            if reuse:
                torch.mul(probabilities[:, lo:hi], keep[:, None], out=result[offset:offset+step])
                del probabilities
                continue
            probabilities = probabilities[:, lo:hi] * keep[:, None]
        result[offset:offset+step].copy_(probabilities)
        del probabilities
    return result.view(*wires.shape[:-1], hi - lo)


def drawn(score, *, noise=None):
    """The index of the greatest of ``score`` on its last axis, a draw among
    equals."""
    tied = score == score.amax(-1, keepdim=True)
    draws = torch.rand(score.shape, device=score.device) if noise is None else noise
    return (tied * draws).argmax(-1)


def spelling_scores(held, kept, inventory, *, promoted=None, extent=None):
    """Cosine match for a percept on its own or together with its native parts."""
    spelled, (wholes, parts) = inventory
    # Small differences distinguish a whole from a contained word. Casting
    # only the final cosine leaves a rounded mixture from the autocast matmul.
    from contextlib import nullcontext
    dtype = torch.promote_types(torch.float32, torch.promote_types(held.dtype, kept.dtype))
    cm = nullcontext() if torch.compiler.is_compiling() else torch.autocast(device_type=held.device.type, enabled=False)
    with cm:
        kept = kept.to(dtype)
        # The inverse solves for unbounded signed coefficients. Match
        # the spelling at the scale of a single observed presence, so a
        # saturated letter cannot erase the other parts of a whole. Its
        # original strength still controls the graded amount emitted.
        from Layers import clamp_activation
        present = clamp_activation(held.to(dtype), -1., 1.)
        mixture = torch.einsum('rbe,rw->bew', present, kept)
        what = F.normalize(mixture, dim=-1, eps=1e-8)
        codes = kept.index_select(0, spelled)
        # A negative part is inert padding for the compiled inventory.
        valid = parts >= 0
        parts = parts.clamp_min(0)
        complete = codes.index_add(0, wholes, kept.index_select(0, parts) * valid[:, None])
        # An isolated percept can be written directly by act. A reading
        # of a whole also lights its nested occurrences. Score both ways
        # the same native spelling can reach the decoder.
        isolated = F.linear(what, F.normalize(codes, dim=-1, eps=1e-8)).to(dtype)
        nested = F.linear(what, F.normalize(complete, dim=-1, eps=1e-8)).to(dtype)
        # The inverse retains the signed evidence for each native row as
        # well as its projected code. A substring alone can resemble a
        # longer spelling's complete code even when its row has no evidence.
        # Equally supported forms compete on the code match alone. When
        # none has positive evidence the mixture still supplies the match.
        support = present.index_select(0, spelled).permute(1, 2, 0).clamp_min(0.)
        # Match the same two hypotheses in the native row basis too.
        # Correlated learned codes can conceal which rows were active. The
        # row-space cosine counts each constituent once, regardless of its
        # code norm, and normalizes wholes by the size of their support.
        magnitude = support.norm(dim=-1, keepdim=True)
        part_support = present.index_select(0, parts).permute(1, 2, 0).clamp_min(0.)
        pooled = support.index_add(-1, wholes, part_support * valid)
        size = codes.new_ones(len(codes)).index_add(0, wholes, valid.to(codes))
        norm = magnitude.clamp_min(1e-8)
        single = (isolated + support / norm) / 2
        combined = (nested + pooled / (norm * size.sqrt())) / 2
        # Matching the components of a longer spelling does not by
        # itself support its own row (e.g. a word and its marked form).
        deficit = support.amax(-1, keepdim=True) - support
        scores = torch.where(magnitude > 0, torch.maximum(single, combined) - deficit,
                             torch.maximum(isolated, nested))
        if extent is not None:
            # A located input occupies a known bracket. A candidate for
            # one byte cannot fill a wider reading when the inverse also
            # supports a complete spelling there. Keep the graded fallback
            # if the whole has no positive evidence.
            lengths, widths = extent
            fits = (support > 0) & (widths[..., None] == lengths)
            scores = torch.where(fits.any(-1, keepdim=True) & ~fits,
                                 scores.amin(-1, keepdim=True) - 1., scores)
        if promoted is not None:
            # Direct, admitted readings identify a lexical whole. Candidate
            # projections of its letters supply evidence for the mixture,
            # but cannot displace it. A proper run is not a second whole.
            active = (support > 0) & promoted[spelled]
            inside = support.new_zeros(*support.shape[:-1], len(held))
            inside.index_add_(-1, parts, active.index_select(-1, wholes).to(support) * valid)
            maximal = active & (inside.index_select(-1, spelled) == 0)
            scores = torch.where(maximal.any(-1, keepdim=True) & ~maximal,
                                 scores.amin(-1, keepdim=True) - 1., scores)
        return scores


def _paste_tiles(q_t, offsets, paste_idx, amounts, when, when_code):
    """Paste consecutive offsets in order, bounding both product workspaces."""
    B, E, L, channels = offsets.shape
    A = q_t.size(1)
    # matmul broadcasts q over the tile too. Include that copy and either
    # right-hand side when sizing the largest individual temporary.
    dim = max(channels, 0 if when is None else when.size(-1))
    per_lane = max(1, A * E, A * dim, E * dim)
    functional = torch.is_grad_enabled() or torch.compiler.is_compiling()
    # At B48 even one byte offset can take 192 MiB. Slice the private
    # destinations by lane too. No accumulator is shared between lanes.
    lanes = max(1, (1 << 24) // per_lane)
    if not functional and B > lanes:
        for first in range(0, B, lanes):
            sl = slice(first, first + lanes)
            _paste_tiles(q_t[sl], offsets[sl], paste_idx, amounts[sl],
                         None if when is None else when[sl],
                         None if when_code is None else when_code[sl])
        return amounts, when
    tile = max(1, lanes // max(1, B))
    for start in range(0, L, tile):
        rhs = offsets[:, :, start:start + tile].permute(0, 2, 1, 3)
        pasted = torch.matmul(q_t[:, None], rhs).reshape(B, -1, channels).to(amounts)
        if functional:
            indices = paste_idx[start:start + tile].flatten()
            amounts = amounts.scatter_add(1, indices[None, :, None].expand_as(pasted), pasted)
        else:
            # At offset j every destination is unique and consecutive.
            # Accumulate in spelling order without an atomic per channel.
            for j, page in enumerate(pasted.split(A, dim=1), start):
                amounts[:, j:j + A].add_(page)
            del page
        del pasted
        if when is not None:
            time_rhs = rhs.sum(-1, keepdim=True) * when_code[:, None]
            times = torch.matmul(q_t[:, None], time_rhs).reshape(B, -1, when.size(-1)).to(when)
            if functional:
                when = when.index_add(1, indices, times)
            else:
                for j, page in enumerate(times.split(A, dim=1), start):
                    when[:, j:j + A].add_(page)
                del page
            del time_rhs, times
    return amounts, when


def _reverse_core(model, sub, field, rand_what=None, rand_where=None, prepared_basic=None, concepts=None, prediction=None):
    """The input's reconstruction leaf by leaf (rule 79; §19.133): each
    reading's own concept goes back through the order-zero Sigma and the
    first Pi to the basic percept it recreates; the percept is taken apart;
    its ``.what`` is matched against the percept codebook and its ``.where``
    wires against the grid; the matched percept is pasted at the matched
    place. Both matches are graded, so the cost's gradient reaches what
    reads them; the decoded bytes are the greatest of each, a draw among
    equals."""
    from util import TheXMLConfig
    if field.wires is None:
        raise ValueError("a field is reconstructed from its readings' own .where wires")
    cs, ps = model._concept_owner(), model.perceptualSpace
    basic, radix, registry = cs.basic_percepts, ps.percept_store, model.where_registry
    decoder = radix.activity_decoder
    B, E = field.where.shape[:2]
    # Each leaf's concepts of every order at their inventory rows, two
    # lanes each (for, against).
    cs.install_order_zero()
    from SentenceField import field_concepts
    from Salience import reverse
    from Understanding import HeldField
    is_held = getattr(field, 'is_held', None)
    if is_held is None:
        is_held = isinstance(field, HeldField)
    from Understanding import MotorCortex
    is_motor = getattr(field, 'is_motor', None)
    if is_motor is None:
        is_motor = isinstance(field, MotorCortex)
    if prepared_basic is None:
        rows = list(range(len(basic.index)))
        kept = basic.kept_whats()
        whats = row_table(basic, 'what_mask', [r not in basic.place_rows for r in rows], field.evidence.device, torch.bool)
        spelled, table, pull = _spelling_inventory(basic)
        spelled = row_table(basic, 'spell_rows', spelled, kept.device)
    else:
        rows, kept, whats, spelled, table, pull = prepared_basic
    if prediction is not None:
        held = prediction
        value = field.evidence
    elif is_motor:
        # The output boundary has resolved the accumulated motor points
        # against the shared spelling and placement inventory.
        activity = field.motor_activity
        held = F.pad(activity, (0, 0, 0, 0, 0, len(rows) - activity.shape[0]))
        value = field.evidence
    else:
        if concepts is None:
            concepts = field_concepts(cs, field)
        session = getattr(model, '_inverse_session', None)
        learning = session.receipts if session is not None and session.recording else None
        held = reverse(cs, concepts, rows, charted=True, present_only=not is_held,
                       learning=learning)
        value = concepts
    if kept.device != held.device:
        kept = kept.to(device=held.device, non_blocking=True)
    has_rows = bool(len(rows))
    # Each row's presence, signed: a row below zero is not the greatest
    # where any row is above zero, and in the what's mixture it weighs
    # against its own code.
    # A leaf's .what is present as its greatest row that keeps a what is,
    # through the chart (tanh); a place row gives back no .what.
    presence = (torch.tanh((held * whats[:, None, None]).amax(0)) if has_rows
                else value.new_zeros(B, E))
    said = getattr(field, 'said', None)
    if said is not None and not is_motor and not is_held:
        # A standalone delimiter belongs to the explicit percept below.
        # An inverse spelling at its location would otherwise write a
        # second, possibly longer, percept beyond the delimiter.
        start, end = field.where.unbind(-1)
        direct = ((said[..., 0] >= 0)[:, None] &
                  (said[:, None, :, 1] == start[..., None])).any(-1)
        presence = presence.masked_fill(direct & (end == start + 1), 0.)
    value = value[..., 0]
    # The .what against the percept codebook: each leaf's graded amount of
    # each byte at each offset of the percept it recreates.
    if table.device != value.device:
        table = table.to(value.device, non_blocking=True)
    P, L = table.shape
    position = index_range(L, value.device)
    if P:
        extent = None
        if prediction is None and not is_motor and not is_held:
            extent = ((table >= 0).sum(-1), field.where[..., 1] - field.where[..., 0])
        score = spelling_scores(held, kept, (spelled, pull), extent=extent,
                                promoted=basic.promoted if prediction is not None else None)
        w = torch.softmax(float(TheXMLConfig.get('architecture.reconstructionWhatSharpness')) * score, -1).to(presence.dtype)
        choice = drawn(score.detach(), noise=rand_what)
        del score
    else:
        choice = torch.zeros(B, E, dtype=torch.long, device=value.device)
    # Finish the address reduction before allocating the occurrence x byte
    # page. Keep the two draws in their original order.
    # The .where wires against the grid; a reading with no wires has no place.
    t0, t1 = registry._ranges['motor' if is_motor else 'text']
    grid = registry.grid.detach().to(value.device).float()
    wires = field.wires.to(device=value.device, dtype=torch.float32, non_blocking=True)
    tiled = bool(getattr(model, 'rounds_per_commit', 0) or getattr(model, 'no_backprop', False))
    restrict = tiled and not torch.compiler.is_compiling() and not torch.is_grad_enabled()
    q = where_match(wires, grid, registry.axes, float(TheXMLConfig.get('architecture.reconstructionWhereSharpness')),
                    distance_maps=getattr(registry, 'distance_maps', None),
                    tiled=tiled, text_range=(t0, t1) if restrict else None)
    if not restrict:
        nearest = q.argmax(-1)
        of_text = wires.ne(0).any(-1) & (nearest >= t0) & (nearest < t1)
        q = q[..., t0:t1] * of_text[..., None]
    q = q.to(value)
    place = drawn(q.detach(), noise=rand_where)
    if P:
        spelt_key = (id(table), table._version, table.device, w.dtype)
        cached_spelt = getattr(basic, '_cached_spelt_2d', None)
        if cached_spelt is not None and cached_spelt[0] == spelt_key:
            spelt_2d = cached_spelt[1]
        else:
            spelt_2d = (table[..., None] == index_range(256, table.device)).to(w).reshape(P, L * 256)
            if not torch.compiler.is_compiling():
                basic._cached_spelt_2d = (spelt_key, spelt_2d)
        offsets = ((w * presence[..., None]).reshape(B * E, P) @ spelt_2d).reshape(B, E, L, 256)
    else:
        offsets = value.new_zeros(B, E, L, 256)
    A = t1 - t0
    # Paste: byte i of a leaf's percept at its place plus i.
    width = A + L
    amounts = value.new_zeros(B, width, 256)
    when_code = ps.subspace.whenEncoding.encode(field.when[..., 0].long()).to(value) if ps.subspace.nWhen else None
    when = None if when_code is None else value.new_zeros(B, width, when_code.shape[-1])
    if is_held:
        # The readings overlap (a word, its letters, the whole input): each
        # leaf's percept is pasted at its greatest place, by its match
        # there, and where two paste at one place the stronger stands, as
        # the decoded bytes take the greater.
        at = (place[..., None] + position).reshape(B, -1)                       # [B, E * L]
        pasted = q.gather(-1, place[..., None])[..., None] * offsets             # [B, E, L, 256]
        # Local reconstruction owns this zero page. Avoid a second full
        # address-by-byte allocation while reducing overlapping witnesses.
        reduce = (amounts.scatter_reduce if torch.is_grad_enabled() or torch.compiler.is_compiling()
                  else amounts.scatter_reduce_)
        amounts = reduce(1, at[..., None].expand(-1, -1, 256),
                         pasted.reshape(B, -1, 256).to(amounts.dtype), 'amax', include_self=True)
        del reduce
        if when is not None:
            strength = pasted.sum(-1)[..., None] * when_code[:, :, None]         # [B, E, L, D]
            when = when.scatter_reduce(1, at[..., None].expand(-1, -1, when.shape[-1]),
                                       strength.reshape(B, -1, when.shape[-1]).to(when.dtype), 'amax', include_self=True)
    else:
        if L:
            q_t = q.transpose(-2, -1)
            paste_idx = position[:, None] + index_range(A, value.device)[None, :]
            amounts, when = _paste_tiles(q_t, offsets, paste_idx, amounts, when, when_code)
    del offsets
    # A percept said with no concept row (a delimiter held between two
    # readings) is pasted whole at its own start: each byte of its spelling.
    if said is not None:
        rows, starts = said[..., 0], said[..., 1]
        C = decoder.spellings.shape[1]
        reach = index_range(C, value.device)
        spelt_rows = rows.clamp_min(0)
        destinations = starts[..., None] + reach
        said_in = ((rows >= 0)[..., None] & (reach < decoder.lengths[spelt_rows][..., None])
                   & (destinations < width)).flatten(1)
        said_at = torch.where(said_in, destinations.flatten(1), width - 1)
        said_bytes = decoder.spellings[spelt_rows].long().flatten(1)
        if torch.is_grad_enabled() or torch.compiler.is_compiling():
            said_mask = torch.zeros(B, width * 256 + 1, dtype=torch.bool, device=amounts.device)
            said_idx = torch.where(said_in, said_at * 256 + said_bytes, width * 256)
            said_mask.scatter_(1, said_idx, said_in)
            said_mask = said_mask[:, :width * 256].reshape(B, width, 256)
            amounts = torch.where(said_mask, amounts.clamp_min(1.0), amounts)
        else:
            # Write witnesses directly instead of allocating a second byte
            # page and a full boolean mask. Padding cannot win a maximum.
            idx = torch.where(said_in, said_at * 256 + said_bytes, 0)
            votes = torch.where(said_in, 1., -torch.inf).to(amounts)
            amounts = amounts.flatten(1).scatter_reduce_(
                1, idx, votes, 'amax', include_self=True).view(B, width, 256)
    # The decoded bytes: each leaf's greatest percept at its greatest place.
    rows_of = byte_rows(radix).to(value.device)
    with torch.no_grad():
        bytes_at = (table.index_select(0, choice.reshape(-1)).reshape(B, E, L) if P else
                    table.new_full((B, E, L), -1))
        ids_at = torch.where(bytes_at >= 0, rows_of[bytes_at.clamp_min(0)], -1)
        values = (presence * w.gather(-1, choice[..., None])[..., 0] if P else presence) * q.gather(-1, place[..., None])[..., 0]
        values = values[..., None] * (ids_at >= 0)
        at = (place[..., None] + position).reshape(B, -1)
        strength = values.new_zeros(B, width).scatter_reduce(1, at, values.reshape(B, -1), 'amax', include_self=True)
        best = values.reshape(B, -1) == strength.gather(1, at)
        live = best & (values.reshape(B, -1) > 0)
        selected = torch.zeros(B, width, dtype=torch.long, device=value.device).scatter(
            1, torch.where(live, at, width - 1), torch.where(live, ids_at.reshape(B, -1).clamp_min(0), 0))
        if said is not None:
            # Each byte of a said percept is its byte's row, at full strength.
            strength = strength.scatter_reduce(1, said_at, said_in.to(strength), 'amax', include_self=True)
            selected = selected.scatter(1, torch.where(said_in, said_at, width - 1),
                                        torch.where(said_in, rows_of[said_bytes].clamp_min(0), selected.gather(1, torch.full_like(said_at, width - 1))))
        positions = index_range(width + 1, value.device, start=1)
        emitted_end = torch.where((strength > 0).any(0), positions, 0).amax().clamp_min(1)
        # The buffer holds the sentence's extent, so that a percept not put
        # back is missing at its places, and whatever is pasted beyond it.
        ends = torch.where((field.where[..., 0] >= t0) & (field.where[..., 1] <= t1), field.where[..., 1] - t0, 0)
        extent = emitted_end.maximum(ends.amax()) if ends.numel() else emitted_end
        from HostReads import free
        if not free(extent):
            from Meaning import require_sentence_tensor
            require_sentence_tensor(extent < len(decoder.positions),
                                    'a reconstructed sentence exceeds decoder position capacity', OverflowError)
            span = min(width, len(decoder.positions) - 1)
        else:
            span = int(extent)
            if span >= len(decoder.positions):
                raise OverflowError('a reconstructed sentence exceeds decoder position capacity')
    amounts, strength, selected = amounts[:, :span], strength[:, :span], selected[:, :span]
    # The pasted code: each byte's prototype by its amount.
    prototypes = radix._basis.lookup_rows(rows_of.clamp_min(0)).to(value) * (rows_of >= 0)[:, None].to(value)
    code = amounts @ prototypes
    muxed = int(ps.subspace.nWhat + ps.subspace.nWhere + ps.subspace.nWhen)
    code = F.pad(code, (0, muxed - code.shape[-1]))
    where_indices = ps._radix_where_indices
    if where_indices and where_indices[0] >= radix.dim:
        # A byte pasted at a place is at that place: the grid's row there.
        # The paste page includes spelling overflow and a sentinel. They
        # have no addresses in this box, even if another box follows it.
        pt = F.pad(grid[t0:t0 + min(span, A)], (0, 0, 0, max(0, span - A)))
        where_band = torch.cat((pt, pt), -1) if len(where_indices) == 2 * pt.shape[-1] else pt
        code[..., where_indices] = (where_band * amounts.sum(-1)[..., None]).to(code)
    if when is not None:
        code[..., -ps.subspace.nWhen:] = when[:, :span].to(code)
    recovered = sub.carrier_like()
    recovered._radix_activity = NativeActivity(selected, strength, code, amounts)
    return recovered


def general_inventory(said, pull, table, batch, device):
    """Dynamo specializes zero and one even on dynamic axes. Keep the said
    list, the substring pulls and the spelling width in the general regime
    with entries that name nothing: no said row, no witness, no byte. A
    table of single-byte spellings has one column until the first longer
    form arrives; padded, both compile one graph."""
    if said is None:
        said = torch.full((batch, 2, 2), -1, dtype=torch.long, device=device)
    elif said.shape[1] < 2:
        said = F.pad(said, (0, 0, 0, 2 - said.shape[1]), value=-1)
    if len(table) and len(pull[0]) < 2:
        pad = (0, 2 - len(pull[0]))
        pull = F.pad(pull[0], pad), F.pad(pull[1], pad, value=-1)
    if table.shape[1] < 2:
        table = F.pad(table, (0, 2 - table.shape[1]), value=-1)
    return said, pull, table


class _ReverseInput:
    """Unified carrier passed to compiled ``_reverse_core`` so Dynamo never guards on field subclass type."""
    __slots__ = ('where', 'when', 'wires', 'said', 'motor_activity', 'evidence', 'is_motor', 'is_held')

    def __init__(self, where, when, wires, said, motor_activity, evidence, is_motor, is_held):
        self.where = where
        self.when = when
        self.wires = wires
        self.said = said
        self.motor_activity = motor_activity
        self.evidence = evidence
        self.is_motor = is_motor
        self.is_held = is_held


def reverse(model, sub, field, *, _core_fn=None):
    """The input's reconstruction leaf by leaf (rule 79; §19.133): draw host
    tie-breakers before entering compiled regions so Inductor preserves host
    RNG replay order."""
    if getattr(field, 'said', None) is not None:
        radix = model.perceptualSpace.percept_store
        radix.activity_decoder.sync(radix.inverse_table)
    if getattr(field, 'motor_values', None) is not None:
        from MotorCortex import decode
        field = field.with_changes(motor_activity=decode(model._concept_owner(), field))
    prediction = getattr(model, '_opening_prediction', None)
    if _core_fn is None:
        return _reverse_core(model, sub, field, prediction=prediction)
    cs, registry = model._concept_owner(), model.where_registry
    cs.install_order_zero()
    from SentenceField import field_concepts
    from Understanding import HeldField, MotorCortex
    is_motor = isinstance(field, MotorCortex)
    is_held = isinstance(field, HeldField)
    concepts = field.evidence if is_motor or prediction is not None else field_concepts(cs, field)
    basic = cs.basic_percepts
    B, E = field.where.shape[:2]
    dev = concepts.device
    alloc = getattr(cs, '_concept_allocator', None)
    if alloc is not None:
        alloc.layer(0)._symbol_members(dev)
    rows_list = list(range(len(basic.index)))
    rows_t = index_range(len(rows_list), dev)
    kept_what = basic.kept_whats()
    whats = row_table(basic, 'what_mask', [r not in basic.place_rows for r in rows_list], dev, torch.bool)
    spelled_raw, table, pull = _spelling_inventory(basic)
    spelled_t = row_table(basic, 'spell_rows', spelled_raw, dev)
    table = table.to(dev)
    P = len(spelled_raw)
    t0, t1 = registry._ranges['motor' if is_motor else 'text']
    rand_what = torch.rand((B, E, P), device=dev) if P else None
    rand_where = torch.rand((B, E, t1 - t0), device=dev)
    motor_activity = getattr(field, 'motor_activity', None) if is_motor else None
    said, pull, table = general_inventory(getattr(field, 'said', None), pull, table, B, dev)
    reverse_input = _ReverseInput(
        field.where, field.when, field.wires, said, motor_activity, field.evidence, is_motor, is_held)
    # The paste loop specializes on spelling width. Reserve a small
    # common page for newly admitted forms. -1 contributes no bytes.
    if getattr(model, 'no_backprop', False) and table.size(1) < 16:
        table = F.pad(table, (0, 16 - table.size(1)), value=-1)
    def _md(t, *dims):
        if torch.is_tensor(t):
            for d in dims:
                if t.ndim > d and t.shape[d] >= 2:
                    torch._dynamo.maybe_mark_dynamic(t, d)
    _md(concepts, 2)
    _md(said, 1)
    _md(field.where, 1)
    _md(field.when, 1)
    _md(field.wires, 1)
    _md(motor_activity, 0, 2)
    cs._mark_owner_sparse_dynamic(dev)
    _md(rows_t, 0)
    _md(kept_what, 0)
    _md(whats, 0)
    _md(spelled_t, 0)
    for indices in pull:
        _md(indices, 0)
    _md(table, 0, 1)
    _md(rand_what, 1, 2)
    _md(rand_where, 1)
    return _core_fn(model, sub, reverse_input, rand_what, rand_where,
                    (rows_t, kept_what, whats, spelled_t, table, pull), concepts=concepts, prediction=prediction)


def word_texts(surface, where):
    """Read decoded bytes at the supplied field brackets, independent of input."""
    values = surface[:, 0].detach().long().cpu().tolist()
    return tuple(tuple(bytes(row[lo:hi]).decode('utf8', 'replace')
                       for lo, hi in spans if hi > lo)
                 for row, spans in zip(values, where.cpu().tolist()))
