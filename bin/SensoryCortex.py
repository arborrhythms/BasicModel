"""An indexed text opening and a bounded, per-pump field of occurrences."""
from typing import NamedTuple

import torch


class Index(NamedTuple):
    # A local codebook for this weight version. An occurrence is just an
    # address into it plus the two endpoints already owned by PerceptBank.
    what: torch.Tensor
    address: torch.Tensor
    tick: torch.Tensor
    capacity: int
    factors: tuple


def dictionary(what):
    """Coalesce exactly equal content without a dynamic unique/host count.

    Ordering only proposes neighbors. Compare the entire graded code before
    sharing a slot. Reserve enough slots even for all-distinct inputs.
    Independent differentiable occurrences retain their own gradients.
    """
    flat = what.flatten(0, 1).contiguous()
    slots = torch.arange(len(flat), device=flat.device)
    if flat.requires_grad or not flat.numel():
        return flat, slots.view(what.shape[:2])
    weights = torch.arange(1, flat.size(1) + 1, device=flat.device, dtype=torch.float32).sqrt()
    order = (flat.float() * weights).sum(1).argsort()
    ordered = flat.index_select(0, order)
    first = torch.nn.functional.pad((ordered[1:] != ordered[:-1]).any(1), (1, 0), value=True)
    group = first.long().cumsum(0) - 1
    # One write per representative. The unused tail is padding, never read.
    destination = torch.where(first, group, len(flat) - (~first).long().cumsum(0))
    codes = torch.empty_like(flat).index_copy_(0, destination, ordered.masked_fill(~first[:, None], 0.))
    return codes, torch.empty_like(group).scatter_(0, order, group).view(what.shape[:2])


def index_input(bank, capacity):
    """Retire the wide mux and opening intermediates after open attention."""
    from BasicPercepts import what_of
    if capacity < 1:
        raise ValueError('architecture.sensoryCortex must be positive')
    if (bank.cortex is None or bank.registry is None or bank.when_band is None
            or not bank.shared_instant or not bank.when_band.size(1)):
        return bank
    codes, address = dictionary(what_of(bank.table, bank.width))
    result = bank._with_table(bank.table.new_empty(0))
    factors = bank.cortex
    if (bank.read_basis is not None and bank.read_basis[2] is bank.read_basis[3]
            and bank.rows_read_meta is not None and bank.rows_read_meta[-1]):
        # For a shared, frozen grid the same Pi match drives both directions.
        # Retain one activation matrix. The live state factor is applied
        # only in the cortex, after the gather.
        factors = (bank.cortex[2],)
    tick = bank.when_band[:, :1].clone()
    object.__setattr__(result, 'indexed', Index(codes, address, tick, capacity, factors))
    object.__setattr__(result, 'when_band', tick.expand_as(bank.when_band))
    # Opening geometry and field factors were evaluated once. Keep only
    # the matched factors used in the pump, never a second opening basis.
    return result


def expand_factors(factors):
    if len(factors) == 1:
        drive, = factors
        return drive, drive.new_ones((1, 1, 1)), drive
    return factors


def materialize(bank, index, valid, span, token):
    """Gather only selected codes. Source time is independent of selection time."""
    from BasicPercepts import muxed
    source = bank.indexed
    address = source.address.gather(1, index)
    what = source.what.index_select(0, address.flatten()).view(*index.shape, bank.width)
    live = valid & (span[..., 1] > span[..., 0])
    offset = bank.registry._ranges['text'][0]
    where = bank.registry.span_band(span + offset).detach().to(what)
    ticks = torch.where((token >= 0)[..., None], source.tick.to(what), 0.)
    bands = torch.cat((where, ticks), -1)
    lanes = torch.stack((bands, 1 - bands), -1) * live[..., None, None]
    return muxed(what * live[..., None], lanes)


def inspection(bank):
    """Cold full view for standalone consumers of the opening."""
    if getattr(bank, 'indexed', None) is None:
        return bank
    all_rows = torch.arange(bank.token.size(1), device=bank.token.device)[None].expand_as(bank.token)
    table = materialize(bank, all_rows, bank.span[..., 1] > bank.span[..., 0], bank.span, bank.token)
    result = bank._with_table(table)
    content, factor, read = expand_factors(bank.indexed.factors)
    object.__setattr__(result, 'cortex', (content, factor.expand_as(content), read))
    return result


def select(bank, own, expected, location, attachment, index, valid, capacity, *, return_positions=False):
    """Select live occurrences by downward illumination. Reserve an operand
    needed for this pump's graph response, even if previously consumed.
    Return source order within the selected set for stable ties.
    """
    if index.size(1) <= capacity:
        return (index, valid, None) if return_positions else (index, valid)
    read = bank.indexed.factors[-1]
    with torch.no_grad(), torch.autocast(device_type=own.device.type, enabled=False):
        # A basic row supplies positive evidence. A request on the
        # opposing lane must not illuminate that row as positive evidence.
        match = torch.bmm(expected.detach()[..., 0].float().T.unsqueeze(1),
                          read.permute(1, 0, 2).float()).squeeze(1)
        if location is not None and bank.place_axes is not None:
            from architecture import POINT_WIRES, WHERE_WIRES
            direction = location.detach()[:, :WHERE_WIRES, 0].float()
            start, end = bank.place_axes[0]
            gate = 2 * torch.sigmoid((start * direction[:, None, :POINT_WIRES] +
                                      end * direction[:, None, POINT_WIRES:]).sum(-1))
            match = (1 + match.clamp_min(0)) * gate
        else:
            match = 1 + match.clamp_min(0)
        score = own * match
        score = score.gather(1, index).masked_fill(~valid, -torch.inf)
        if attachment is not None:
            score = score.masked_fill(valid & (index == attachment[:, None]), torch.inf)
        keep = score.argsort(dim=1, descending=True, stable=True)[:, :capacity].sort(1).values
    result = index.gather(1, keep), valid.gather(1, keep)
    return (*result, keep) if return_positions else result


def source_position(field, occurrence):
    """Translate a cortex position to the original coverage address."""
    return torch.where(occurrence >= 0, field.index.gather(1, occurrence.clamp_min(0)[:, None])[:, 0], -1)


def local_position(field, position):
    match = (field.index == position[:, None]) & (position >= 0)[:, None]
    return torch.where(match.any(1), match.long().argmax(1), -1)


def fixation_gain(native, support, parent, live, span, drive, brackets, cursor):
    """Orient to adjacent complete extents. Preserve native part competition.

    A cut with conceptual evidence can be read without a native motor row.
    The motor still receives only the exact-extent witnesses in events.
    """
    start, end = brackets.unbind(-1)
    forward = drive >= 0
    near = torch.where(forward, start, -end)
    last = torch.where(forward, cursor[:, 1:], -cursor[:, :1])
    ahead = live & (near >= last)
    seek = torch.where(ahead.any(1, keepdim=True), ahead, live)
    edge = near.masked_fill(~seek, torch.iinfo(near.dtype).max).amin(1, keepdim=True)
    address = parent.clamp_min(0)
    whole = (span == brackets.gather(1, address[..., None].expand(-1, -1, 2))).all(-1)
    available = (parent >= 0) & live.gather(1, address) & (support > 0)
    complete = whole & available & (drive != 0)
    next_extent = (near == edge).gather(1, address)
    # One likelihood ratio for continuity, another for an intact bracket.
    odds = drive.abs().clamp_max(8.).exp()
    gain = torch.where(next_extent, odds, 1.) * torch.where(complete, odds, 1.)
    return native | complete, gain
