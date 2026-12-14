"""Immediate parts and wholes from the concept store's direct membership codes.

Keep Sigma positions, never snapshots of learned weights. A symbol's complete
Pi membership supplies the constituent seats for its position. The basic
Sigma already has percept seats as inputs. Neither path needs a spread graph.
"""
from dataclasses import dataclass

import torch

from util import TheXMLConfig


@dataclass(frozen=True)
class Entry:
    reference: tuple
    weight: float
    swap: float
    words: tuple


def threshold():
    """The least weight at which an entry is read as present."""
    return float(TheXMLConfig.get('architecture.structureReadThreshold', default=1e-3))


def _words(owner, reference):
    definitions = getattr(owner, 'definitions', None)
    if reference[0] != 'sym' or definitions is None:
        return ()
    return tuple(int(word) for word in definitions.words(reference[1]))


@dataclass(frozen=True)
class _Rows:
    """Compressed direct membership. A row holds (other seat, Sigma position)."""
    offsets: torch.Tensor
    other: torch.Tensor
    positions: torch.Tensor

    @classmethod
    def pack(cls, size, row, other, positions):
        order = row.argsort(stable=True)
        offsets = torch.nn.functional.pad(row.bincount(minlength=size).cumsum(0), (1, 0))
        return cls(offsets, other[order], positions[order])

    def read(self, row, store):
        start, stop = self.offsets[row:row + 2].tolist()
        if start == stop:
            return ()
        weights = store.values
        signed = weights.index_select(0, self.positions[start:stop].to(weights.device))
        return zip(self.other[start:stop].tolist(), signed.tolist(), strict=True)


def _direct(owner, row, *, upward):
    store = owner._concept_allocator.layer(0)
    if not store.nnz or not store._thing_columns:
        return ()
    size = int(owner.nVectors)
    # The inventory replaces its address tensors on a change of Sigma
    # selection, Pi membership, allocated rows, device or checkpoint.
    topology = store.inventory_indices(size, store._device())
    cached = store.__dict__.get('_direct_membership')
    if cached is None or cached[0] is not topology[0]:
        # Thought consumes named entries on the host. Pack once per topology,
        # preserving Sigma order down and Pi column then Sigma order up.
        entries, targets, columns, seats, complete = (t.cpu() for t in topology)
        live = torch.nn.functional.pad(complete, (0, 1))[columns]
        columns = columns[live]
        members = seats[columns]
        at, slot = (members >= 0).nonzero(as_tuple=True)
        member = members[at, slot]
        parent = targets[live][at]
        position = entries[live][at]
        down = _Rows.pack(size, parent, member, position)
        by_symbol = columns[at].argsort(stable=True)
        up = _Rows.pack(size, member[by_symbol], parent[by_symbol], position[by_symbol])
        cached = store.__dict__['_direct_membership'] = topology[0], down, up
    return cached[2 if upward else 1].read(row, store)


def _entries(owner, reads, work, *, percept=False):
    least, found = threshold(), {}
    for seat, signed in reads:
        if signed == 0 or abs(signed) < least:
            continue
        cid = seat if percept else owner.concept_id_at_row(seat)
        if cid is None or int(cid) < 0:
            continue
        reference = ('percept' if percept else 'sym', int(cid))
        if reference in found:
            continue
        if work is not None and not work.consume('expansion'):
            break
        found[reference] = Entry(reference, abs(signed), -1. if signed < 0 else 1., _words(owner, reference))
    return list(found.values())


@torch.no_grad()
def parts(owner, cid, *, work=None):
    """The entries of concept ``cid``'s reading, ``[Entry]``."""
    row = owner._concept_row_of(int(cid))
    if row is None:
        return []
    sigma = getattr(owner, 'order_zero', None)
    if sigma is not None and row < sigma.nOutput:
        return _entries(owner, sigma.entries(row), work, percept=True)
    return _entries(owner, _direct(owner, row, upward=False), work)


@torch.no_grad()
def wholes(owner, cid, *, work=None):
    """The concepts that read a symbol holding concept ``cid``, ``[Entry]``."""
    row = owner._concept_row_of(int(cid))
    if row is None:
        return []
    return _entries(owner, _direct(owner, row, upward=True), work)


@torch.no_grad()
def readers(owner, percept, *, work=None):
    """The concepts of order zero that read basic percept ``percept``."""
    sigma = getattr(owner, 'order_zero', None)
    if sigma is None:
        return []
    rows = sigma.rows_reading(int(percept))
    if not rows:
        return []
    weights = sigma.entry(rows, [int(percept)] * len(rows))
    return _entries(owner, zip(rows, weights.tolist(), strict=True), work)


def structural_witnesses(domain, ids, *, downward):
    """Reflexive structural queries. Immediate weighted entries remain distinct."""
    matched = ids[..., None] == domain.ids
    at = matched.long().argmax(-1)
    return domain.witnesses(at, downward=downward) & matched.any(-1, keepdim=True)
