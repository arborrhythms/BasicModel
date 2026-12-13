"""Paired conceptual evidence; the final axis is presence and counterevidence.

The live field is [concept, batch, bracket, 2]. Each bracket owns one where
and when pair; concepts have no individual coordinates. Native percept events
retain the support used for inverse attribution. No signed scalar stores this
field.
"""
import torch


def union(values, dim):
    """Idempotent union: repeated support contributes its maximum once."""
    if values.shape[dim] == 0:
        return values.sum(dim=dim)
    return values.amax(dim=dim)


def symbols(field):
    """Read [concept, batch, 2] without cancelling heterogeneous evidence."""
    if field.ndim != 4 or field.shape[-1] != 2:
        raise ValueError('concept evidence requires [concept, batch, occurrence, 2]')
    return union(field, dim=2)


def corners(pair):
    """Derived true-only, false-only, both and neither; never storage."""
    positive, negative = pair.unbind(-1)
    return torch.stack((positive * (1 - negative), negative * (1 - positive),
                        positive * negative, (1 - positive) * (1 - negative)), -1)


def both_on_rows(lanes, inputs, entry_rows, entry_inputs, weights, degrees, rows, *, n_inputs, n_rows):
    """Join each occupied Sigma entry's evidence, then read both poles of
    each requested row. Each entry gives its input's lanes through its
    sign in ``degrees`` (:meth:`Layers.NotLayer.exchange`: one as they
    are, minus one exchanged)."""
    from Layers import NotLayer
    positions = torch.arange(len(inputs), device=inputs.device)
    # An absent percept contributes the neutral factor to the product.
    source = inputs.new_full((n_inputs + 1,), -1)
    source.scatter_reduce_(0, torch.where((inputs >= 0) & (inputs < n_inputs), inputs, n_inputs),
                           positions, reduce='amax')
    at = source[entry_inputs]
    padded = torch.cat((lanes, lanes.new_zeros(1, *lanes.shape[1:])))
    evidence = padded.index_select(0, torch.where(at >= 0, at, len(inputs)))
    evidence = NotLayer.exchange(evidence, degrees)
    factors = torch.where((weights.abs() > 0)[:, None, None, None], (1. - evidence).clamp_min(0.), 1.)
    index = entry_rows[:, None, None, None].expand_as(factors)
    product = lanes.new_ones(n_rows + 1, *lanes.shape[1:]).scatter_reduce(0, index, factors, reduce='prod')
    both = (1. - product).amin(-1)
    seats = torch.where((rows >= 0) & (rows < n_rows), rows, n_rows)
    if rows.ndim == 1:
        return both.index_select(0, seats)
    return both.gather(0, seats[..., None].expand(-1, -1, both.shape[-1]))


def in_extents(position_evidence, position_spans, extents):
    """Keep [C,B,E,L,2] position pairs and read [C,B,E,2] extent evidence.

    Inclusion follows half-open input spans. A position must be wholly
    inside its subject, so a tile crossing an extent boundary cannot leak
    its evidence into either neighbouring subject.
    """
    if position_evidence.ndim != 4 or position_evidence.shape[-1] != 2:
        raise ValueError('position evidence requires [concept,batch,position,2]')
    if (position_spans.shape != (*position_evidence.shape[1:3], 2)
            or extents.ndim != 3 or extents.shape[0] != position_evidence.shape[1]
            or extents.shape[-1] != 2):
        raise ValueError('position spans and extents must match the evidence batch')
    position_spans, extents = position_spans.to(position_evidence.device), extents.to(position_evidence.device)
    ps, pe = position_spans.unbind(-1)
    es, ee = extents.unbind(-1)
    mask = ((ps[:, None] >= es[:, :, None]) & (pe[:, None] <= ee[:, :, None])
            & (pe[:, None] > ps[:, None]) & (ee[:, :, None] > es[:, :, None]))
    positions = position_evidence.unsqueeze(2) * mask[None, ..., None]
    return union(positions, dim=3), positions


def coincidence(when):
    """[stream, instant, reading] support at each valid interval start.

    A set of half-open intervals intersects iff all contain the latest
    start. Sampling starts avoids joining disjoint ends of a long reading.
    """
    start, end = when.unbind(-1)
    valid = (start >= 0) & (end > start)
    instant = start.unsqueeze(-1)
    return (valid.unsqueeze(-1) & valid.unsqueeze(1)
            & (start.unsqueeze(1) <= instant) & (instant < end.unsqueeze(1)))


def simultaneous(values, support):
    """Union nonnegative evidence at each instant, keeping streams separate."""
    if not values.shape[2]:
        return values
    if values.shape[2] == 1:
        return values * support[..., :1]
    # Bound the temporary for wide inventories.
    tile = max(1, (1 << 20) // max(1, values.numel()))
    pieces = []
    for mask in support.split(tile, dim=1):
        selected = values.unsqueeze(2).masked_fill(~mask[None, ..., None], -torch.inf)
        strongest = selected.amax(3)
        pieces.append(strongest.masked_fill(~mask.any(-1)[None, ..., None], 0))
    return torch.cat(pieces, dim=2)


def colocate(products, support):
    """Pool distinct local symbol responses in their own scalar seats.

    As in FieldPi.field, each contribution fills a fraction of the
    remaining room. A maximum would erase every weaker response and its
    gradient. No conceptual coordinate enters this operation.
    """
    if products.shape[2] <= 1:
        return simultaneous(products, support)
    active = products.unsqueeze(2) * support[None, ..., None]
    return 1 - (1 - active).prod(3)
