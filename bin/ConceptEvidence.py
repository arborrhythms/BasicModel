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
    if support.size(-1) == 1:
        # Every valid reading has the same time. Reduce once, retaining
        # amax tie gradients, then publish at each valid location.
        mask = support[None]
        best = values.masked_fill(~mask, -torch.inf).amax(2, keepdim=True)
        return torch.where(mask, best, 0.)
    # Bound the temporary for wide inventories.
    tile = max(1, (1 << 20) // max(1, values.numel()))
    pieces = []
    # For short compiled sentences let Inductor fuse the masked max.
    # Splitting by a runtime extent specializes on every new tile count.
    # Retain the bounded eager path for large scenes.
    masks = ((support,) if torch.compiler.is_compiling() and support.shape[1] <= 32
             else support.split(tile, dim=1))
    absent = ~support
    masks = (absent,) if len(masks) == 1 else absent.split(tile, dim=1)
    def strongest_at(values, mask):
        return values.unsqueeze(2).masked_fill(mask[None, ..., None], -torch.inf).amax(3)

    # amax normally saves its full masked input for tie gradients. Keep
    # the shared values and interval masks and recreate one tile at a time.
    replay = (not torch.compiler.is_compiling() and torch.is_grad_enabled()
              and values.requires_grad and values.numel() * support.shape[1] > (1 << 20))
    for mask in masks:
        if replay:
            from torch.utils.checkpoint import checkpoint
            pieces.append(checkpoint(strongest_at, values, mask, use_reentrant=False,
                                     preserve_rng_state=False))
        else:
            pieces.append(strongest_at(values, mask))
    strongest = pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=2)
    return strongest.masked_fill(absent.all(-1)[None, ..., None], 0)


def colocate(products, support):
    """Multiply the scalar activations of each symbol across readings active
    at a shared instant, preserving monotonicity across zero."""
    if products.shape[2] <= 1:
        return simultaneous(products, support)
    factors = support[None, ..., None]
    return torch.where(factors, products.unsqueeze(2), 1.).prod(3) * factors.any(3)


def placement(owner, reading, like):
    """Native location and clock wires for each occurrence, before any Pi."""
    registry = getattr(owner, 'where_registry', None)
    if reading is None or registry is None or reading.where is None or reading.when is None:
        return None
    from RowTime import encoder
    start, end = reading.where.unbind(-1)
    valid = (start >= 0) & (start < registry.capacity) & (end > start)
    from Proprioception import where_code
    where = where_code(registry, reading.where).to(like)
    wires = getattr(reading, 'wires', None)
    if wires is not None:
        if wires.size(-1) < where.size(-1):
            wires = torch.cat((wires, where[..., wires.size(-1):]), -1)
        where = torch.where(wires.any(-1, keepdim=True), wires.to(like), where)
    where = where * valid[..., None]
    tick, stop = reading.when.unbind(-1)
    when = encoder().encode(tick.clamp_min(0), stop.clamp_min(0)).to(like)
    when = when * ((tick >= 0) & (stop > tick))[..., None]
    what = reading.active_what() if hasattr(reading, 'active_what') else getattr(reading, 'what', None)
    return what, torch.cat((where, when), -1)


def mux(pooled, lanes, bands, width, *, sensory=False):
    """Mux the active .what, .where and .when before the meaning tail.

    Locations belong to an occurrence, not to a stored seat. The strongest
    activity on each pole carries the shared bands once, regardless of how
    many alternative seats respond to this occurrence.
    """
    if bands is None or not lanes.shape[0]:
        return pooled
    native, bands = bands
    from architecture import WHERE_WIRES, WHEN_WIRES
    if width + bands.size(-1) > pooled.size(-1) and bands.size(-1) == 2 * WHERE_WIRES + WHEN_WIRES:
        # A point-width Pi has tied endpoint coefficients. Preserve the clock.
        start, end, clock = bands.split((WHERE_WIRES, WHERE_WIRES, WHEN_WIRES), -1)
        bands = torch.cat(((start + end) * .5, clock), -1)
    if width + bands.shape[-1] > pooled.shape[-1]:
        return pooled
    strength = lanes.amax(0).clamp(0, 1)
    located = strength.unsqueeze(-1) * bands.unsqueeze(-2)
    what = pooled[..., :width]
    if sensory and native is not None:
        # Only order zero reads percept vectors. Higher orders inherit
        # scalar symbol responses and form their own conceptual content.
        what = (what + strength.unsqueeze(-1) * native.to(what).unsqueeze(-2)).clamp_max(1.)
    return torch.cat((what, located, pooled[..., width + bands.shape[-1]:]), -1)
