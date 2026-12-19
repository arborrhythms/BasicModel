"""Sentence-local buckets of physical concept seats, shared by look and salience."""
from typing import NamedTuple

import torch


class Geometry(NamedTuple):
    rows: torch.Tensor
    live: torch.Tensor
    inverse: torch.Tensor
    order_widths: tuple = ()

    def take(self, values):
        """Read a possibly shorter physical field, zeroing missing seats and padding."""
        n = values.shape[0]
        if not n:
            return values.new_zeros(self.rows.shape[0], *values.shape[1:])
        live = (self.live & (self.rows < n)).reshape(-1, *([1] * (values.ndim - 1)))
        return torch.where(live, values.index_select(0, self.rows.clamp_max(n - 1)), 0.)

    def expand_rows(self, compact, size):
        """Restore the public address space, routing all padding into a sink."""
        target = torch.where(self.live & (self.rows < size), self.rows, size)
        return compact.new_zeros(size + 1, *compact.shape[1:]).index_add(0, target, compact)[:size]


def prepare_geometry(model, owner):
    """Snapshot admission outside the round graph. Every nonempty order takes
    its next power of two seats, bounded by that order's own capacity.
    Holes and grammar reservations need no prefix assumption. Padding reads
    an admitted row so no unassigned code ever reaches a norm or projection.
    """
    reader = model.inputSpace.look_network
    layers = getattr(getattr(owner, '_concept_allocator', None), '_layers', None)
    if not layers or not getattr(reader, 'concept_dim', 0) or not hasattr(owner, '_order_caps'):
        return
    device = owner.similarity_codebook.W.device
    caps = owner._order_caps()
    revision = (device, caps, tuple((tuple(layer._tensor_row_keys),
                                    getattr(layer, '_record_revision', 0)) for layer in layers.values()))
    geometry = getattr(owner, '_look_geometry', None)
    if getattr(owner, '_look_revision', None) != revision:
        seats = sorted({r for layer in layers.values() for r in layer._tensor_row_keys
                        if 0 <= r < owner.nVectors})
        rows, live, order_widths = [], [], []
        start = end = 0
        for capacity in caps:
            end += capacity
            stop = start
            while stop < len(seats) and seats[stop] < end:
                stop += 1
            n = stop - start
            if n:
                pad = min(capacity, 1 << (n - 1).bit_length()) - n
                rows.extend(seats[start:stop] + [seats[start]] * pad)
                live.extend([True] * n + [False] * pad)
                order_widths.append(n + pad)
            elif capacity:
                order_widths.append(0)
            start = stop
        positions = [len(rows)] * owner.nVectors
        for pos, row in enumerate(rows):
            if live[pos]:
                positions[row] = pos
        inverse = torch.tensor(positions, dtype=torch.long, device='cpu')
        ids = torch.tensor(rows, dtype=torch.long, device='cpu')
        mask = torch.tensor(live, dtype=torch.bool, device='cpu')
        geometry = Geometry(ids.to(device), mask.to(device), inverse.to(device), tuple(order_widths))
        owner._look_geometry, owner._look_revision = geometry, revision
    for module in (reader, reader.encoding):
        if module._geometry is not geometry:
            module.clear_caches()
            module._geometry = geometry
