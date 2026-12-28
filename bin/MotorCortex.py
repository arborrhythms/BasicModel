"""Motor cortex buffer and ``act``'s own network.

``act`` reads cognition and STM and forms the stroke: what to write and
where. Each ``act()`` runs :class:`MotorNetwork` over the round's shared
encoding (:class:`LookNetwork.Encoded`: the fields' summaries, the binding
seats, proprioception's rows and the tree readout) and the live symbolic
activation state (:class:`CognitiveState`), whose symbols it weighs, and
paints one brush stroke into the accumulating motor-cortex canvas. The
place of its own last stroke reaches it on proprioception's rows
(``Proprioception.last_stroke``). At sentence close, that accumulated
:class:`Understanding.MotorCortex` buffer writes to output and earns credit
independently via the ``output`` objective.
"""

from __future__ import annotations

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


def stroke_width(width, articulation):
    """Per-lane addresses reachable by a stroke, independent of batch size."""
    lexical = getattr(articulation, 'lexical', None)
    direct = articulation.percepts.flatten(1).size(1)
    if lexical is not None:
        direct += lexical.percepts.flatten(1).size(1)
    return max(width, direct)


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
    from Memory import STMChunks as C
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
        extent = shape - 1
        signal = displacement.reshape(-1, 2, WHERE_AXES, AXIS_WIRES)
        command = signal.mean((1, 3))
        noise = torch.randn_like(command) if explore else torch.zeros_like(command)
        delta = ((command + noise).tanh() * extent).round().long()
        target = (registry.place(address) + delta).maximum(origin).minimum(origin + extent)
        valid = (address >= 0) & where.ne(0).any(-1)
        moved = registry.band(registry.address(target)).to(where)
        score = noise * (extent > 0) * valid[:, None] / (2 * AXIS_WIRES)
        score = score[:, None, :, None].expand_as(signal).reshape_as(displacement)
        return torch.where(valid[:, None], moved, where), score

    def junctions(self, encoded, tree, canvas, acting, articulation, grid, capacity, *, witness=False, summit=None, acquired=None):
        """Read the graph's native addresses at issue time, before imagination."""
        from Articulation import Temporal
        from GraphPump import bottom_rows
        from Memory import STMChunks as C
        from Proprioception import MotorJunctions
        from SentenceAttends import strongest

        direction = None
        query, displacement = self._query(encoded) if summit is None else summit.stroke(encoded)
        responses = canvas[0].size(-1)
        temporal = isinstance(articulation, Temporal)
        cursor = self._cursor(displacement, grid, canvas[3], canvas[0].size(1),
                              at=articulation.end(canvas) if temporal and articulation.widths is not None else None)
        slot = C.at(tree)
        at = slot.clamp_min(0)
        code = motor_root(tree, at)
        width = min(query.size(1), code.size(1))
        alignment = F.cosine_similarity(query[:, :width].float(), code[:, :width].float(), dim=1)
        pressure = acting * torch.sigmoid(self.select_bias + alignment)
        if temporal:
            # The output has a place of its own. Only the reconstruction
            # keeps the places of the input.
            if summit is not None:
                # Advance on a new source occurrence, never on another
                # tick of pressure at the same source. The delayed source
                # stays fixed even as the prompt advances.
                from Proprioception import last_stroke
                fresh = articulation.current_drive() & acquired
                cursor = torch.where((fresh | (canvas[3] == 0))[:, None],
                                     cursor, last_stroke(canvas))
            unsaid = articulation.unsaid(tree)
            articulation, where = articulation.from_tree(tree), cursor
            rows, _, local = bottom_rows(slot[:0], articulation, capacity)
            activity = local.activity(query.new_zeros(len(rows), len(slot)))
            ids, power = strongest(rows, activity, responses)
            response = self.response(ids).clamp(0., 1.)
            words = articulation.lexical
            if words is not None:
                # An address alone cannot learn both silence in isolation
                # and speech in context. Use the learned lexical decision
                # for a refused word or a choice among accepted words.
                match = ((ids[:, :, None] == words.percepts[:, None, :, 0])
                         & words.live[:, None] & ~words.sensory[:, None])
                drive = words.scores[:, None].masked_fill(~match, -torch.inf).amax(-1)
                conditional = (drive < 0) | (words.live.sum(-1, keepdim=True) > 1)
                use = match.any(-1) & conditional & articulation.current_drive()[:, None]
                response = torch.where(use, drive.tanh().relu(), response)
            power = power * response.to(power)
            # A word the motor declines is still put out, as zeros.
            silent = (unsaid >= 0) & ~(ids >= 0).any(-1)
            ids = torch.cat((torch.where(silent, unsaid, ids[:, 0])[:, None], ids[:, 1:]), 1)
        else:
            ids = C.gather(tree[C.PERCEPTS], at)
            power = C.gather(tree[C.PERCEPT_ACTIVITY], at)
            power = torch.where((slot >= 0)[:, None] & (ids >= 0), power, 0.)
            ids = ids.masked_fill(power <= 0, -1)
            where = C.gather(tree[C.WHERE], at)
            if summit is not None and summit.exploring:
                registry = self._local_session.model.where_registry
                where, direction = self.spatial_stroke(registry, where, displacement,
                                                       self.training and witness)
            if articulation is not None:
                rows, _, local = bottom_rows(slot[:0], articulation, capacity)
                activity = local.activity(power.new_zeros(len(rows), len(slot)))
                spoken, strength = strongest(rows, activity, responses)
                extra = responses - ids.size(1)
                if extra > 0:
                    ids = F.pad(ids, (0, extra), value=-1)
                    power = F.pad(power, (0, extra))
                lexical = strength.gt(0).any(-1, keepdim=True)
                ids = torch.where(lexical, spoken, ids)
                power = torch.where(lexical, strength, power)
                # A single sensory cue has no advancing word cursor. Repeated
                # pressure belongs to its existing stroke, as for a delayed
                # temporal source. New text occurrences retain their positions.
                from Proprioception import last_stroke
                same = articulation.sensory.any(-1) & (canvas[3] > 0)
                cursor = torch.where(same[:, None], last_stroke(canvas), cursor)
                where = torch.where(lexical, cursor, where)
                if direction is not None:
                    direction = direction.masked_fill(lexical, 0.)
        if witness and summit is not None and not torch.compiler.is_compiling():
            trace = getattr(getattr(self, '_local_session', None), 'conditioning', None)
            if trace is not None:
                available = (slot >= 0) & ((ids >= 0) & (power > 0)).any(1)
                trace.advance(encoded, available, pressure, torch.sigmoid(self.select_bias + alignment),
                              direction, displacement)
        result = MotorJunctions(ids, power, where, pressure)
        return (result, code, query, displacement) if witness else result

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
