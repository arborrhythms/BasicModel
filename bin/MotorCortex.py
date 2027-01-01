"""The motor canvas and the network that issues stroke intent.

The shared descent ends at stamped columns. Their values and power
ascend through order zero on the next pump. The canvas is decoded
and credited at sentence close.
"""

from __future__ import annotations

from typing import NamedTuple
import math
import weakref

import torch
from torch import nn
from torch.nn import functional as F

from BasicPercepts import WHERE_WIRES
from LookNetwork import (
    _CodebookNormalizedLinear,
    _CodebookBank,
    _normalized_linear,
)


def open_canvas(batch, capacity, dim, like, registry=None, *, intensity=False):
    """Fixed motor locations with no evidence until the first descent."""
    if registry is None:
        from WhereRegistry import WhereRegistry
        registry = WhereRegistry([('motor', capacity)])
    grid = registry.motor_grid(capacity, intensity=intensity).detach().to(like.device)
    return (like.new_zeros(batch, len(grid), dim),
            like.new_zeros(batch, len(grid), 1),
            grid.unsqueeze(0).expand(batch, -1, -1).contiguous(),
            torch.zeros(batch, device=like.device, dtype=torch.long))


def write(canvas, junctions, reading=None, mask=None):
    """Snap an admitted request to the closest stamped band and accumulate there."""
    points, power, places, count = canvas
    if reading is not None:
        power, previous = power.split(1, -1)
    point, gain, where, drive = junctions
    from Salience import illuminate_motor
    nearest, at = illuminate_motor(places, where, mask=mask)
    target = torch.arange(points.size(1), device=count.device) == at[:, None]
    amount = (drive[:, None] * gain).to(power)
    accepted = amount.squeeze(-1) > 0
    from Meaning import require_sentence_tensor
    room = (count < points.size(1)) | (nearest == 0)
    require_sentence_tensor(~accepted | room, 'motor junction exceeds canvas capacity',
                            OverflowError, streams=True)
    accepted = accepted & room
    active = target & accepted[:, None]
    found = (target & (power.squeeze(-1) > 0)).any(1)
    delta = amount.masked_fill(amount < 0, 0.)[:, None]
    total = power + delta
    blended = torch.lerp(points, point[:, None].to(points),
                         (delta.float() / total.float().clamp_min(1.e-12)).to(points))
    value = torch.where(power > 0, blended, point[:, None].to(points))
    points = torch.where(active[..., None], value, points)
    power = torch.where((target & room[:, None])[..., None], total.clamp_max(1.), power)
    exact = places.gather(1, at[:, None, None].expand(-1, 1, places.size(2))).squeeze(1)
    if reading is not None:
        # The Pi response changes only at the addressed column. Cache its
        # seat beside power, never as a substitute for the actual canvas.
        changed = points.gather(1, at[:, None, None].expand(-1, 1, points.size(2)))
        seat = read_columns(changed, places.size(1), *reading)
        power = torch.cat((power, torch.where(active[..., None], seat[..., None].to(previous), previous)), -1)
    feedback = junctions._replace(where=exact).feedback(accepted)
    return (points, power, places, count + (accepted & ~found).long()), feedback


class Strokes(NamedTuple):
    values: torch.Tensor
    valid: torch.Tensor
    where: torch.Tensor
    gain: torch.Tensor
    pressure: torch.Tensor
    query: torch.Tensor
    displacement: torch.Tensor
    head: torch.Tensor | None = None
    point: torch.Tensor | None = None
    spatial: torch.Tensor | None = None


def modality_mask(slot_spatial, stroke_spatial):
    """Restrict illumination to the stroke's own effector modality when present."""
    mask = slot_spatial[None, :] == stroke_spatial[:, None]
    return mask | ~mask.any(1, keepdim=True)


def address(owner, points):
    """Inverse of located_value at the receiving boundary."""
    end = address_start(owner)
    if end is None or end < WHERE_WIRES:
        return points.new_zeros(*points.shape[:-1], WHERE_WIRES)
    return points[..., end-WHERE_WIRES:end]


def stamp(owner, points, wires):
    """Encode supervised and exploration targets at perceptual entry."""
    target = points.clone()
    address(owner, target).copy_(wires)
    return target


def exploration_bank(owner, points, stamps, text_cols):
    """Explore stamped places as well as forms, even with a single intensity."""
    basic = owner.basic_percepts
    text = sorted(set(basic.runs) | set(basic.words.values()))
    spatial = [r for r in basic.sensory_rows() if basic.is_value(r)]
    targets = []
    for rows, grid in ((text, stamps[:text_cols]), (spatial, stamps[text_cols:])):
        if rows and len(grid):
            at = torch.arange(max(len(rows), len(grid)), device=points.device)
            targets.append(stamp(owner, points[rows][at % len(rows)], grid[at % len(grid)]))
    return torch.cat(targets) if targets else points[:0]


def receivers(owner, bank, native=None):
    """Stage order-zero content and dorsal responses at the receiving boundary.

    A sparse binding can include a place and several content edges. Recover
    the strongest positive place independently so content mass cannot scale
    the phase of the address. The form itself comes from the tied codebook.
    Also track each row's effector modality (text vs. spatial/intensity).
    """
    sigma = owner.order_zero
    points = bank[:sigma.nOutput]
    forms = content(points, address_start(owner))
    from Salience import dorsal_places
    places = dorsal_places(owner, address(owner, points))
    basic = owner.basic_percepts
    spatial = torch.zeros(sigma.nOutput, dtype=torch.bool, device=points.device)

    def is_spatial(row):
        row = int(row)
        return row < len(basic.occurrences) and (basic.is_value(row) or row in basic.things)

    mapping = (native.items() if native is not None
               else ((seat, row) for row, seat in owner._concept_allocator.brought.items()))
    for seat, row in mapping:
        if seat < sigma.nOutput and not basic.dorsal(row) and is_spatial(row):
            spatial[seat] = True
    if getattr(sigma, 'rf_capacity', 0):
        spatial_rows = [r for r in range(len(basic.index)) if not basic.dorsal(r) and is_spatial(r)]
        if spatial_rows:
            ids = sigma.rf_indices
            cap = basic.capacity
            native_ids = ids.remainder(cap)
            is_place = basic.place_mask.to(ids.device)
            allowed = (ids >= 0) & (ids < cap) & ~is_place[native_ids]
            strength, edge = sigma.rf_weights.masked_fill(~allowed, 0.).max(1)
            source = native_ids.gather(1, edge[:, None]).squeeze(1)
            is_spatial_native = torch.zeros(cap, dtype=torch.bool, device=ids.device)
            is_spatial_native.index_fill_(0, torch.tensor(spatial_rows, dtype=torch.long, device=ids.device), True)
            seats = slice(sigma.rf_start, sigma.rf_start + sigma.rf_capacity)
            use = sigma.rf_live & (strength > 0) & is_spatial_native[source]
            spatial[seats] = spatial[seats] | use
    return forms, places, forms.any(-1), places.any(-1), spatial


def reconstruct(tick, world, down, rows, valid):
    """Resolve independent readings at the physical sensorimotor boundary."""
    from Memory import ParseFrontier as C
    from Salience import illuminate_motor
    sequence = tick.motor
    intent = sequence.intent
    s = tick.reader._walk_state
    owner = s.owner
    registry = tick.reader.model.where_registry
    n = min(owner.order_zero.nOutput, len(s.motor_basis))
    bottom = down[:n, ..., 0].permute(1, 2, 0).clamp(0., 1.)
    # One inverse can return the two poles on different order-zero rows.
    # Preserve the column of a directly located terminal (or resident
    # clause), otherwise resolve its dorsal constituent from the graph.
    chart = getattr(s, 'receivers', None)
    if chart is None:
        chart = receivers(owner, s.motor_basis, native=getattr(s, 'motor_native', None))
    if len(chart) == 5:
        forms, places, named, placed, spatial_rows = chart
    else:
        forms, places, named, placed = chart
        spatial_rows = torch.zeros_like(named)
    power, response = (bottom * named).max(-1)
    location, dorsal = (bottom * placed).max(-1)
    stroke_spatial = spatial_rows[response]
    heads = intent.focus
    paired = rows.size(1) > heads.size(1)
    if paired:
        heads = torch.cat((heads[:, :1], heads), 1)
    terminal = rows < n
    direct = address(owner, heads)
    explicit = terminal & direct.any(-1)
    wires = torch.where(explicit[..., None], direct,
                        torch.where((location > 0)[..., None], places[dorsal], 0.))
    located = wires.any(-1)
    if intent.where is not None:
        wires = torch.where(located[..., None], wires, intent.where[:, None])
    from architecture import AXIS_WIRES
    x = registry.encoding.decode_index(wires[..., :AXIS_WIRES].float())
    motor = (x < 0) & wires.any(-1)
    sensory = valid & located & (x > 0) & ((power > 0) | (location > 0))
    request = torch.where(sensory[None, ..., None], down, 0.).amax(2, keepdim=True)
    world = torch.where(sensory.any(1)[None, :, None, None], request, world)
    values = forms[response]
    strength = torch.where(terminal, content(heads, address_start(owner)).abs().amax(-1),
                           values.abs().amax(-1)).clamp_max(1.)
    valid = valid & motor & (power > 0) & (strength > 0)
    # Select one issuing head after reconstruction. Keep both terminals
    # together when the primary head unfolded a resident clause.
    if rows.size(1) == 1:
        return world, Strokes(values, valid, wires, power * strength * intent.gain[:, None],
                              intent.pressure, intent.query, intent.displacement,
                              torch.zeros_like(rows[:, 0]), intent.focus[:, 0], stroke_spatial)
    drive = power * valid * strength
    grid = tick.buffer.painted[2]
    slot_spatial = getattr(s, 'motor_slot_spatial', None)
    if paired:
        drive = torch.cat((drive[:, :2].amax(1, keepdim=True), drive[:, 2:]), 1)
    head = drive.argmax(1)
    first = head + (head > 0).long() if paired else head
    where = C.gather(wires, first)
    at = first[:, None]
    if paired:
        first_spatial = C.gather(stroke_spatial, first)
        mask = None if slot_spatial is None else modality_mask(slot_spatial, first_spatial)
        _, start = illuminate_motor(grid, where, mask=mask)
        following = start + valid[:, 0].long()
        if slot_spatial is not None:
            text_limit = (~slot_spatial).long().sum()
            limit = torch.where(first_spatial, grid.size(1), text_limit)
            limit = torch.where(limit > 0, limit, grid.size(1))
        else:
            limit = torch.full_like(following, grid.size(1))
        next_place = C.gather(grid, following.minimum(limit - 1))
        where = torch.stack((where, next_place), 1)
        at = torch.stack((first, torch.ones_like(first)), 1)
    else:
        where = where[:, None]
    accepted = valid.gather(1, at)
    if paired:
        accepted = torch.stack((accepted[:, 0], accepted[:, 1] & (head == 0) &
                                (following < limit)), 1)
    gain = (power * strength).gather(1, at) * intent.gain[:, None]
    values = values.gather(1, at[..., None].expand(-1, -1, values.size(-1)))
    return world, Strokes(values, accepted, where, gain, intent.pressure, intent.query,
                          intent.displacement, head, C.gather(intent.focus, head),
                          stroke_spatial.gather(1, at))


def content(points, when_start):
    """Erase the two address bands at the M1 boundary, retaining signed content."""
    if when_start is None or when_start < WHERE_WIRES:
        return points
    from architecture import WHEN_WIRES
    result = points.clone()
    result[..., when_start-WHERE_WIRES:when_start+WHEN_WIRES] = 0.
    return result


def address_start(owner):
    model = getattr(owner, '_address_model', None)
    model = model() if model is not None else None
    return model.symbolSpace.ltm_store.when_start if model is not None else None


def vocabulary(owner, like):
    """Tied motor points for the admitted forms, in the STM coordinate space.

    A named form uses the content of its graph concept. An unnamed form
    uses its native continuous code, zero extended to the same width.
    """
    basic = owner.basic_percepts
    n = len(basic.index)
    width = owner.similarity_codebook.W.size(1)
    if not n:
        return like.new_empty(0, width)
    codes = basic.bank_codes(range(n)).detach().to(like)
    if codes.size(1) > width:
        raise ValueError('motor point narrower than a native form')
    points = F.pad(codes, (0, width - codes.size(1)))
    brought = owner._concept_allocator.brought
    if brought:
        rows, seats = torch.tensor(list(brought.items()), device=like.device, dtype=torch.long).T
        named = owner.similarity_codebook.lookup_rows(seats).detach().to(points)
        points = points.index_copy(0, rows, torch.where(named.any(-1, keepdim=True), named, points[rows]))
    # Keep native row numbering for scatter and supervised labels. A
    # zero row is ineligible, including place-only conjunctions.
    dorsal = [r for r in range(n) if basic.dorsal(r)]
    points = content(points, address_start(owner))
    if dorsal:
        points.index_fill_(0, torch.tensor(dorsal, device=points.device), 0.)
    return points


def match_points(values, bank, *, when_start=None):
    """Resolve whole vectors only at the output/credit boundary."""
    values, bank = content(values, when_start), content(bank, when_start)
    with torch.autocast(values.device.type, enabled=False):
        scores = F.normalize(values.float(), dim=-1) @ F.normalize(bank.float(), dim=-1).T
        return scores.masked_fill(~bank.any(-1), -torch.inf).argmax(-1)


def receptors(owner, stamps, native, registry, *, intensity=False):
    """A fixed physical row map for what and the dorsal Pi at each column."""
    from Places import motor_rows
    places, gain = motor_rows(owner.basic_percepts, stamps, registry, intensity=intensity)
    rows = torch.tensor([native.get(i, -1) for i in range(owner.order_zero.nOutput)],
                        device=stamps.device, dtype=torch.long)
    inputs = torch.cat((rows, places))
    strength = torch.cat(((rows >= 0).to(gain), gain))
    return torch.stack((inputs.to(gain), strength), 1)


def read_columns(points, columns, basis, chart, receptors):
    """Nearest eligible native content of a newly blended column."""
    n = len(receptors) - columns
    norms = chart[:n, 0]
    eligible = (receptors[:n, 1] > 0) & (norms > 0)
    with torch.autocast(points.device.type, enabled=False):
        scores = (points.float() @ basis[:n].float().T) * norms.clamp_min(1.e-12).rsqrt()
        return scores.masked_fill(~eligible, -torch.inf).argmax(-1)


def perceive(canvas, receptors):
    """Distinct what and where poles of powered columns for order-zero Sigma."""
    _, reading, places, _ = canvas
    n = receptors.size(0) - places.size(1)
    ids, gain = receptors.unbind(1)
    power, seat = reading.unbind(-1)
    power = power.float().clamp(0., 1.)
    seat = seat.long()
    # Keep occurrences separate until Sigma has bound each pair. Otherwise
    # a word at one stamp could acquire the address of a different word.
    rows = torch.stack((ids[seat], ids[n:].expand_as(power))).long()
    strengths = torch.stack((power * gain[seat], power * gain[n:]))
    return rows, strengths


def visible(canvas):
    """Only actual points, powers and addresses leave the recurrent pump."""
    points, reading, places, count = canvas
    return points, reading[..., :1], places, count


def motor_field(model, canvas):
    """Snapshot the post-symbolic values without ascending the perceptual tower."""
    from Understanding import MotorCortex
    points, power, where, count = canvas
    batch, width = points.shape[:2]
    live = power.squeeze(-1) > 0
    tick = model.when_time.to(count).reshape(-1)[0]
    when = torch.where(live[..., None], torch.stack((tick, tick + 1)), -1)
    return MotorCortex(count.new_empty(0), power.new_zeros(0, batch, width, 2),
                       torch.full_like(when, -1), when, None, where,
                       motor_activity=power.permute(2, 0, 1), motor_values=points)


def decode(owner, field):
    """Express the finished motor points at the shared reconstruction inventory."""
    bank = vocabulary(owner, field.motor_values)
    if not len(bank):
        return field.motor_activity.new_zeros(0, *field.where.shape[:2])
    rows = match_points(field.motor_values, bank, when_start=address_start(owner))
    power = field.motor_activity.clamp(0., 1.) * bank.any(-1)[rows]
    return power.new_zeros(len(bank), *rows.shape).scatter(0, rows[None], power)


def empty_canvas(batch, capacity, attended_width, where_wires=WHERE_WIRES, *, device, dtype,
                 index_dtype=torch.long):
    """Allocate an empty motor-cortex brush-stroke canvas ``(percepts, activity, where, count)``."""
    B = int(batch)
    C = max(1, int(capacity))
    A = max(1, int(attended_width))
    W = int(where_wires)
    return (
        torch.full((B, C, A), -1, dtype=index_dtype, device=device),
        torch.zeros((B, C, A), dtype=dtype, device=device),
        torch.zeros((B, C, W), dtype=torch.promote_types(dtype, torch.float32), device=device),
        torch.zeros((B,), dtype=torch.long, device=device),
    )


def paint_canvas(canvas, stroke):
    """Append brush ``stroke = (percepts, activity, where)`` into ``canvas`` at cursor ``count``.

    Pure-tensor scatter compatible with ``torch.compile(fullgraph=True)``. Rows whose
    cursor has reached capacity leave overflowing columns unpainted.
    """
    percepts, activity, where, count = canvas
    new = (stroke[0] >= 0).any(-1)                                         # [B, K]
    columns = percepts.shape[1]
    target = torch.where(new, count[:, None] + new.long().cumsum(1) - 1, columns).clamp_max(columns)

    def put(old, value):
        wide = torch.cat((old, old[:, :1]), 1)
        index = target.reshape(*target.shape, *([1] * (old.ndim - 2))).expand_as(value)
        return wide.scatter(1, index, value.to(old))[:, :columns]

    return (
        put(percepts, stroke[0]),
        put(activity, stroke[1]),
        put(where, stroke[2]),
        (count + new.long().sum(-1)).clamp_max(columns),
    )


def sum_stroke(canvas, stroke, motor):
    """Commit one stroke per lane. Equal positions share a canvas column.

    A stroke at no pressure leaves even its address unpublished. A stroke
    of zeros at some pressure publishes its address: that is silence said.
    The activity sum retains the derivative with respect to pressure at the
    silent boundary.
    """
    ids, strength, where, count = canvas
    incoming, value, place = stroke
    live = (incoming[:, 0] >= 0).any(-1)
    occupied = (ids >= 0).any(-1)
    same = occupied & (where == place).all(-1)
    found = same.any(-1)
    column = torch.where(found, same.long().argmax(-1), count)
    target = torch.arange(ids.size(1), device=ids.device)[None] == column[:, None]
    write = target & (live & (motor > 0))[:, None]
    # Match percept identities even when the top-k ranking changes.
    old_ids = ids.gather(1, column.clamp_max(ids.size(1)-1)[:, None, None].expand_as(incoming))
    old = strength.gather(1, column.clamp_max(ids.size(1)-1)[:, None, None].expand_as(value))
    match = (old_ids.transpose(1, 2) == incoming) & (incoming >= 0)
    scale = motor[:, None, None].to(value)
    delta = value * scale
    summed = old + (match.to(delta) @ delta.transpose(1, 2)).transpose(1, 2)
    fresh = ~match.any(1, keepdim=True) & (incoming >= 0)
    candidates = torch.cat((old_ids, torch.where(fresh, incoming, -1)), -1)
    scores = torch.cat((summed, torch.where(fresh, delta, 0.)), -1)
    best = scores.masked_fill(candidates < 0, -torch.inf).topk(ids.size(-1), dim=-1).indices
    selected = torch.where(found[:, None, None], candidates.gather(-1, best), incoming)
    total = torch.where(found[:, None, None], scores.gather(-1, best), delta).clamp(0, 1)
    # At zero use a zero-valued differential on the current addressed slot.
    silent = strength + torch.where(target[..., None], delta - delta.detach(), 0.)
    return (torch.where(write[..., None], selected, ids),
            torch.where(write[..., None], total.to(strength), silent),
            torch.where(write[..., None], place.to(where), where),
            count + (write.any(-1) & ~found).long())


def _combine_evidence(current, previous, repeat):
    """An exact repeat supplies one observation shared across two readings."""
    union = current + previous - current * previous
    return torch.lerp(union, (current + previous) * .5, repeat.to(union))


def motor_root(tree, at):
    """Present the cached code to the learned pressure head without changing addresses."""
    from Memory import ParseFrontier as C
    code = C.gather(tree[C.BUFFER], at)
    if len(tree) <= C.READY:
        return code
    ready = C.gather(tree[C.READY], at)
    idea = C.gather(tree[C.IDEA], at)
    return torch.where(ready[:, None], idea.amax(-1).to(code), code)


class SparseMotor(nn.Module):
    """Fixed fan-in Sigma over products of field and proprioceptive rows.

    Each product has one member of each source. Four products drive each
    output pole. A tonic input can learn activity even on an empty field.
    """
    def __init__(self, fields, seats, outputs):
        super().__init__()
        idx = torch.arange(outputs * 4).reshape(outputs, 4)
        self.register_buffer('field', idx % fields, persistent=False)
        self.register_buffer('seat', (idx * 17) % seats, persistent=False)
        self.pi = nn.Parameter(torch.zeros(outputs, 4, 2))
        self.sigma = nn.Parameter(torch.empty(outputs, 4, 2))
        nn.init.uniform_(self.sigma, .125, .25)
        self.tonic = nn.Parameter(torch.zeros(outputs))

    def field_input(self, fields):
        """Minimal prefix covering the fixed modulo routes, including wraparound."""
        return fields[:, :self.field.numel()] if fields.size(1) > self.field.numel() else fields

    def forward(self, fields, proprio):
        x = self.field_input(fields).detach().to(self.pi).sigmoid()[:, self.field]
        p = proprio.to(self.pi).clamp(0, 1)[:, self.seat]
        a, b = self.pi.sigmoid().unbind(-1)
        product = (1 - a * (1 - x)) * (1 - b * (1 - p))
        poles = (product[..., None] * self.sigma.clamp_min(0)).sum(-2)
        return torch.tanh(poles[..., 0] - poles[..., 1] + self.tonic)


class MotorResponse(nn.Module):
    """Two sparse Sigma/Pi stages over one-hot percept addresses.

    A row selects four sums of paired products. The second stage sums two
    weighted products of those responses. Both stages use the same binary
    output error for every target, including zero.
    """
    def __init__(self, capacity):
        super().__init__()
        from Articulation import SELECTION_SCALE
        self.scale = SELECTION_SCALE
        self.hidden = nn.Parameter(torch.empty(capacity, 4, 2, 2).uniform_(.58, .71))
        self.readout = nn.Parameter(torch.empty(capacity, 2).uniform_(.5, 1.) * self.scale)

    def features(self, at):
        left, right = self.hidden[at].unbind(-1)
        return (left * right).sum(-1)

    def forward(self, ids):
        at = ids.clamp_min(0)
        h = self.features(at)
        products = h[..., ::2] * h[..., 1::2]
        score = (products * self.readout[at]).sum(-1) / self.scale
        return score.masked_fill(ids < 0, 0.)

    def loss(self, ids, target, mask, session):
        score = self(ids)
        mask = mask & (ids >= 0)
        normal = mask.sum(-1, keepdim=True).clamp_min(1)
        if session is not None:
            # Local descent on the two sparse stages in selection units.
            at = ids.clamp_min(0)
            h = self.features(at)
            a, b = h[..., ::2], h[..., 1::2]
            error = ((target.float() - score.sigmoid()) * mask / normal)[..., None]
            delta = error * self.readout[at]
            dh = torch.stack((delta * b, delta * a), -1).flatten(-2)
            for weight, change in ((self.readout, error * a * b),
                                   (self.hidden, dh[..., None, None] * self.hidden[at].flip(-1))):
                session.answer(weight, torch.zeros_like(weight).index_add(
                    0, at.flatten(), change.flatten(0, 1).to(weight)))
        loss = F.binary_cross_entropy_with_logits(score.float(), target.float(), reduction='none')
        return ((loss * mask) / normal).sum(-1)


class MotorNetwork(nn.Module):
    """One or two Sigma-Pi layers over cognition and the shared STM read.

    The final layer emits the concept query and the stroke displacement.
    The query weighs live symbols, with the same geometry as the shared
    encoding. Neither the canvas contents nor a second sensory read enters
    the network. The cursor places the stroke on the output grid.
    """

    #: ``training.localBoundaryCut``: credit ends at what this network observes.
    _cut_observation = False

    def __init__(self, rows, width, *, encoding, concept_dim=0, codebook=None, device=None, dtype=None,
                 ergodic=None, certainty=None, sigma_pi=None):
        super().__init__()
        from util import TheXMLConfig
        #: Whether ``act``'s losses can reach a differentiable tree input.
        self.shared_gradient = bool(TheXMLConfig.get('architecture.sharedEncodingGradient', default=True))
        self.use_sigma_pi = bool(TheXMLConfig.get('architecture.sigmaPiPredictors', default=True)
                                 if sigma_pi is None else sigma_pi)
        self.rows = int(rows)
        self.width = int(width)
        self.concept_dim = int(concept_dim)
        self._codebook_ref = None if codebook is None else weakref.ref(codebook)
        self._inv_norm_cache = None

        self.fields_width = encoding.fields_width
        self.query_width = self.concept_dim or max(1, self.rows)
        self.stages = nn.ModuleList()
        self.sparse = SparseMotor(self.fields_width, encoding.proprio_width, self.query_width + WHERE_WIRES)

        # Keep the extra input channels silent until the first update,
        # without zeroing a Pi membership (abs has zero derivative there).
        # Only the dense reader read these (Legacy.motor_dense_query); kept registered for checkpoint keys.
        self.tail_scale = nn.Parameter(torch.zeros(8))
        self.proprio_scale = nn.Parameter(torch.zeros(encoding.proprio_width))
        self.stm_scale = nn.Parameter(torch.zeros(encoding.stm_width))
        # A drive of exactly zero paints nothing, and an act that paints
        # nothing leaves no stroke to teach from. Each direct drive starts
        # with its own draw, above indifference, so an untaught act makes a
        # weak attempt. What a symbol does to its peers is still learned
        # from nothing.
        from Articulation import DRIVE_START
        selection = torch.zeros(self.rows, 2)
        selection[:, 0] = torch.rand(self.rows) * DRIVE_START
        self.selection = nn.Parameter(selection)
        # A fresh motor must not randomly repeat the preceding sentence
        # instead of the word it just acquired. Both sources start above
        # indifference, in separate halves of the same weak drive range.
        temporal = torch.rand(16, 2)
        temporal[:, 0].add_(1.)
        self.temporal_selection = nn.Parameter(temporal * (DRIVE_START / 2))
        self.select_bias = nn.Parameter(torch.full((1,), 3.0))
        self.emit_bias = nn.Parameter(torch.full((1,), -10.0))
        # Temporal contrast across opening/delayed frames on unit-normalized coordinates.
        if self.use_sigma_pi:
            from LookNetwork import sigma_pi_stack
            head_hid = min(self.width, 32)
            self.pressure_sp = sigma_pi_stack(self.query_width, 32, head_hid)
            self.previous_band_sp = sigma_pi_stack(self.query_width, 33, head_hid)
            self.current_band_sp = sigma_pi_stack(self.query_width, 33, head_hid)
        else:
            self.pressure = nn.Parameter(torch.zeros(32, self.query_width))
            self.previous_gain = nn.Parameter(torch.zeros(self.query_width))
            self.current_gain = nn.Parameter(torch.zeros(self.query_width))
            self.previous_band = nn.Parameter(torch.zeros(32, self.query_width))
            self.current_band = nn.Parameter(torch.zeros(32, self.query_width))
        self.where_scale = nn.Parameter(torch.zeros(WHERE_WIRES))
        self.where_bias = nn.Parameter(torch.zeros(WHERE_WIRES))
        self.to(device=device, dtype=dtype)

    def set_sigma(self, sigma):
        for stage in self.stages:
            stage.set_sigma(sigma)

    def paramUpdate(self):
        for stage in self.stages:
            stage.paramUpdate()

    def clear_caches(self):
        """Release cached codebook weights and inverse norms."""
        self._inv_norm_cache = None
        self._unit_cache = None

    _geometry = None
    _codebook_weights_and_inv_norm = _CodebookBank._codebook_weights_and_inv_norm

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        self.adopt_checkpoint(state_dict, prefix)
        current = self.state_dict()
        for name, target in current.items():
            key = prefix + name
            value = state_dict.get(key)
            if value is None or value.shape != target.shape or value.dtype != target.dtype:
                state_dict[key] = target.detach().clone()
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    @torch.no_grad()
    def adopt_checkpoint(self, state, prefix):
        """Project a former dense reader's neutral response onto the tonic.

        Loading is the only time we need the old map. Preserve its output
        direction because temporal contrast and pressure learned that basis.
        The sparse products then learn deviations from this operating point.
        """
        if self.sparse is not None and prefix + 'stages.0.pi.raw' in state:
            from SigmaPi4 import SigmaPi4Layer
            with torch.random.fork_rng(devices=[]):
                inputs = None
                for i in range(2):
                    key = prefix + f'stages.{i}.'
                    if key + 'pi.raw' not in state:
                        break
                    raw = state[key + 'pi.raw']
                    last = prefix + f'stages.{i+1}.pi.raw' not in state
                    size = self.query_width + WHERE_WIRES if last else self.width
                    layer = SigmaPi4Layer(raw.size(1) // 2, raw.size(2), size,
                                         reduce_output=last, ergodic=False).eval()
                    layer.load_state_dict({k[len(key):]: v for k, v in state.items()
                                           if k.startswith(key) and k[len(key):] in layer.state_dict()},
                                          assign=True)
                    if inputs is None:
                        inputs = raw.new_full((1, 2, raw.size(1) // 2), .5)
                    inputs = layer(inputs).clamp(-1 if last else 0, 1)
                state[prefix + 'sparse.tonic'] = torch.atanh(inputs[0].clamp(-.999999, .999999))
                state[prefix + 'sparse.sigma'] = torch.full_like(self.sparse.sigma, .125)

        retired = ('first.', 'second.', 'tail_proj.', 'proprio_proj.', 'stm_proj.',
                   'cursor_proj.', 'emit_query.', 'where_head.', 'stroke_proj.')
        retired += ('stages.',) if self.sparse is not None else ('sparse.',)
        for key in tuple(state):
            if key.startswith(prefix) and key[len(prefix):].startswith(retired):
                del state[key]

    def _query(self, encoded):
        return self.sparse(encoded.fields, encoded.proprio).split((self.query_width, WHERE_WIRES), -1)

    def _cursor(self, displacement, grid, count, capacity, at=None):
        """The next stroke's ``.where``: the byte ``at`` where it is known,
        else one stride of bytes for each stroke painted."""
        B, dev, net_dtype = len(displacement), displacement.device, self.select_bias.dtype
        if grid is not None:
            if at is not None:
                c_idx = at.clamp(0, grid.shape[0] - 1)
            elif count is None:
                c_idx = torch.zeros((B,), dtype=torch.long, device=dev)
            else:
                stride = max(1, min(4, int(grid.shape[0]) // max(1, int(capacity))))
                c_idx = (count.reshape(-1)[:B].to(device=dev, dtype=torch.long) * stride).clamp(0, grid.shape[0] - 1)
            grid_fallback = grid.index_select(0, c_idx)
        else:
            grid_fallback = torch.zeros((B, WHERE_WIRES), device=dev, dtype=net_dtype)
        offset = displacement * self.where_scale + self.where_bias
        if grid is not None and grid.shape[0] > 1:
            # Express a learned displacement in address steps. Ladder wire
            # pitch varies with the capacity of the address registry.
            pitch = (grid[1] - grid[0]).float().norm() / math.sqrt(WHERE_WIRES)
            offset = offset.to(grid_fallback) * pitch
        stroke_where = grid_fallback + offset
        return stroke_where

    @staticmethod
    def spatial_stroke(registry, where, displacement, explore):
        """Translate the operand inside its box, using both corner bands.

        Pool the ladder wires for each axis. A Gaussian perturbation of the
        pooled command yields a local score for its contributing synapses.
        Zero displacement preserves the point. Singleton axes cannot move.
        """
        from architecture import AXIS_WIRES, WHERE_AXES
        address = registry.decode(where)
        boxes = registry._box_table(address.device)
        index = (address[:, None] >= boxes[:, 0]).sum(1).sub(1).clamp_min(0)
        origin, shape = boxes[index, 1:].chunk(2, -1)
        # Extra text cursor planes are outside the spatial effector.
        width, height, depth = shape.unbind(-1)
        extent = torch.stack((width, height, depth.clamp_max(registry.scene_depth)), -1) - 1
        signal = displacement.reshape(-1, 2, WHERE_AXES, AXIS_WIRES)
        command = signal.mean((1, 3))
        noise = torch.randn_like(command) if explore else torch.zeros_like(command)
        delta = ((command + noise).tanh() * extent).round().long()
        target = (registry.place(address) + delta).maximum(origin).minimum(origin + extent)
        valid = (address >= 0) & registry.is_motor(where)
        moved = registry.band(registry.address(target)).to(where)
        score = noise * (extent > 0) * valid[:, None] / (2 * AXIS_WIRES)
        score = score[:, None, :, None].expand_as(signal).reshape_as(displacement)
        return torch.where(valid[:, None], moved, where), score

    def junctions(self, strokes, index):
        """One ordered bottom-level point. No syntax, focus or percept table here."""
        from Proprioception import MotorJunctions
        return MotorJunctions(strokes.values[:, index], strokes.gain[:, index, None],
                              strokes.where[:, index], strokes.pressure * strokes.valid[:, index])

    def _native_unit(self, owner, rows):
        """Reuse the unit response while its routes are unchanged.

        Differentiable readers retain their own tape. The synchronous
        normalization is a detached reference, never an optimizer writer.
        """
        sigma = owner.install_order_zero()
        cacheable = self.sparse is not None or not torch.is_grad_enabled()
        key = None
        if cacheable and not torch.compiler.is_compiling():
            tensors = (*sigma.parameters(), sigma.table)
            if not any(t.is_inference() for t in tensors):
                key = (id(sigma), len(rows), tuple((id(t), t._version, t.device, t.dtype) for t in tensors))
                cached = getattr(self, '_unit_cache', None)
                if cached is not None and key == cached[0]:
                    return cached[1]
        with torch.set_grad_enabled(not cacheable and torch.is_grad_enabled()):
            unit = self.select_bias.new_ones((len(rows), 1, 1))
            lanes = torch.stack((unit, torch.zeros_like(unit)), dim=-1)
            value = (owner.order_zero_field(lanes, rows, range(sigma.nOutput))[:, 0, 0]
                     if len(rows) else unit.new_zeros((sigma.nOutput, 2)))
        if key is not None:
            self._unit_cache = key, value
        return value

    def express(self, owner, down, brush, *, acting=None, articulation=None):
        from Salience import visualize
        from SentenceAttends import strongest
        stroke_where, pressure = brush
        rows = range(len(owner.basic_percepts.index))
        lit = visualize(owner, down, rows, present_only=True, signed=True)
        activity = lit.amax(2)
        if articulation is not None:
            activity = articulation.activity(activity)
        percepts, strength = strongest(rows, activity)
        # Keep the chosen addresses even at zero pressure. The cursor and
        # time band record an executed stroke independently of its intensity.
        strength = strength * pressure.to(strength)
        if acting is not None:
            act_mask = acting.reshape(-1).bool().to(percepts.device)
            percepts = torch.where(act_mask[:, None], percepts, -1)
            strength = torch.where(act_mask[:, None], strength, 0)
            stroke_where = torch.where(act_mask[:, None], stroke_where.to(percepts.device), 0)
        return percepts[:, None, :], strength[:, None, :].to(down.dtype), stroke_where[:, None, :]


def install(model):
    """Install ``model.outputSpace.motor_network``, ``act``'s own network."""
    from util import TheXMLConfig

    model.outputSpace.motor_network = None
    owner = model._concept_owner() if hasattr(model, '_concept_owner') else None
    if owner is None or not hasattr(owner, 'similarity_codebook') or not model.attention_budget:
        return
    encoding = getattr(model, 'shared_encoding', None)
    if encoding is None:
        return
    width = int(TheXMLConfig.get('architecture.requestReadWidth'))
    device = owner.similarity_codebook.W.device
    with torch.random.fork_rng(devices=[]):
        model.outputSpace.motor_network = MotorNetwork(
            int(owner.nVectors),
            width,
            encoding=encoding,
            concept_dim=int(owner.concept_dim),
            codebook=owner.similarity_codebook,
            device='cpu',
        ).to(device)
        model.outputSpace.motor_network.response = MotorResponse(owner.basic_percepts.capacity).to(device)
