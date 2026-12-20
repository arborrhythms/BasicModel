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

    A zero write leaves even its address unpublished. The activity sum
    retains the derivative with respect to pressure at the silent boundary.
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

    def forward(self, fields, proprio):
        x = fields.detach().to(self.pi).sigmoid()[:, self.field]
        p = proprio.to(self.pi).clamp(0, 1)[:, self.seat]
        a, b = self.pi.sigmoid().unbind(-1)
        product = (1 - a * (1 - x)) * (1 - b * (1 - p))
        poles = (product[..., None] * self.sigma.clamp_min(0)).sum(-2)
        return torch.tanh(poles[..., 0] - poles[..., 1] + self.tonic)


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

        depth = TheXMLConfig.get('architecture.motorLayers', default=1)
        if str(depth) not in ('1', '2'):
            raise ValueError('architecture.motorLayers must be 1 or 2')
        depth = int(depth)
        self.fields_width = encoding.fields_width
        self.query_width = self.concept_dim or max(1, self.rows)
        self.stages = nn.ModuleList()
        inputs = self.fields_width + 8 + encoding.proprio_width + encoding.stm_width
        self.four_lane = int(TheXMLConfig.get('architecture.sigmaPiVersion', default=4)) >= 4
        self.sparse = (SparseMotor(self.fields_width, encoding.proprio_width, self.query_width + WHERE_WIRES)
                       if (TheXMLConfig.get('architecture.singlePump', default=True) or
                           TheXMLConfig.get('architecture.synchronousRounds', default=False)) else None)
        for i in range(depth if self.sparse is None else 0):
            last = i == depth - 1
            outputs = self.query_width + WHERE_WIRES if last else self.width
            if self.four_lane:
                from SigmaPi4 import SigmaPi4Layer
                layer = SigmaPi4Layer(inputs, self.width, outputs, reduce_output=last,
                                      ergodic=ergodic, certainty=certainty)
            else:
                from Legacy import SigmaPiLayer
                layer = SigmaPiLayer(inputs, self.width, outputs)
            self.stages.append(layer)
            inputs = outputs

        # Keep the extra input channels silent until the first update,
        # without zeroing a Pi membership (abs has zero derivative there).
        self.tail_scale = nn.Parameter(torch.zeros(8))
        self.proprio_scale = nn.Parameter(torch.zeros(encoding.proprio_width))
        self.stm_scale = nn.Parameter(torch.zeros(encoding.stm_width))
        self.selection = nn.Parameter(torch.zeros(self.rows, 2))
        self.temporal_selection = (nn.Parameter(torch.zeros(8, 2))
                                   if TheXMLConfig.get('architecture.singlePump', default=True) else None)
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
                    layer = SigmaPi4Layer(raw.size(1), raw.size(2), size,
                                         reduce_output=last, ergodic=False).eval()
                    layer.load_state_dict({k[len(key):]: v for k, v in state.items()
                                           if k.startswith(key) and k[len(key):] in layer.state_dict()},
                                          assign=True)
                    if inputs is None:
                        inputs = raw.new_full((1, 2, raw.size(1)), .5)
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
        if self.sparse is not None:
            return self.sparse(encoded.fields, encoded.proprio).split((self.query_width, WHERE_WIRES), -1)
        if self._cut_observation:
            encoded = encoded._replace(fields=encoded.fields.detach(), tail=encoded.tail.detach(),
                                       proprio=encoded.proprio.detach(), stm=encoded.stm.detach())
        stm = encoded.stm if self.shared_gradient else encoded.stm.detach()
        features = torch.cat((encoded.fields.to(self.select_bias),
                              encoded.tail.to(self.tail_scale) * self.tail_scale,
                              encoded.proprio.to(self.proprio_scale) * self.proprio_scale,
                              stm.to(self.stm_scale) * self.stm_scale), dim=-1)
        # The signed summaries include log masses and unbounded STM
        # projections. Map both polarities into the Pi membership domain.
        lanes = torch.stack((features, -features), dim=-2).sigmoid()
        for i, stage in enumerate(self.stages):
            value = stage(lanes)
            if i + 1 < len(self.stages):
                lanes = value.clamp(0., 1.) if self.four_lane else torch.stack(
                    (value, -value), dim=-2).clamp_min(0.)
        return value.split((self.query_width, WHERE_WIRES), dim=-1)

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

    def junctions(self, encoded, tree, canvas, acting, articulation, grid, capacity, *, witness=False):
        """Read the graph's native addresses at issue time, before imagination."""
        from Articulation import Temporal
        from GraphPump import bottom_rows
        from Memory import STMChunks as C
        from Proprioception import MotorJunctions
        from SentenceAttends import strongest

        query, displacement = self._query(encoded)
        responses = canvas[0].size(-1)
        temporal = isinstance(articulation, Temporal)
        cursor = self._cursor(displacement, grid, canvas[3], canvas[0].size(1),
                              at=articulation.end(canvas) if temporal and articulation.widths is not None else None)
        slot = C.at(tree)
        at = slot.clamp_min(0)
        code = C.gather(tree[C.BUFFER], at)
        width = min(query.size(1), code.size(1))
        alignment = F.cosine_similarity(query[:, :width].float(), code[:, :width].float(), dim=1)
        pressure = acting * torch.sigmoid(self.select_bias + alignment)
        if temporal:
            # The output has a place of its own. Only the reconstruction
            # keeps the places of the input.
            articulation, where = articulation.from_tree(tree), cursor
            rows, _, local = bottom_rows(slot[:0], articulation, capacity)
            activity = local.activity(query.new_zeros(len(rows), len(slot)))
            ids, power = strongest(rows, activity, responses)
        else:
            ids = C.gather(tree[C.PERCEPTS], at)
            power = C.gather(tree[C.PERCEPT_ACTIVITY], at)
            power = torch.where((slot >= 0)[:, None] & (ids >= 0), power, 0.)
            where = C.gather(tree[C.WHERE], at)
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
                where = torch.where(lexical, cursor, where)
        result = MotorJunctions(ids, power, where, pressure)
        return (result, code, query, displacement) if witness else result

    def project_concepts(self, cognitive_state, *, encoded, count=None, capacity=1, text_grid=None,
                         native_unit=None, return_pressure=False):
        """Map live symbols into weighted concept activations ``[B, V, 2]``
        and ``.where``. ``encoded``: the round's shared encoding
        (:class:`LookNetwork.Encoded`), of which the fields' summaries, the
        binding seats, proprioception's rows and the tree readout are
        read. ``cognitive_state`` gives the symbols the stroke weighs.
        With ``native_unit``, express proposed order-zero presence in the
        learned Sigma coordinates, and emit novel upper proposals separately."""
        if torch.is_tensor(cognitive_state):
            symbols = cognitive_state
            base = int(symbols.shape[1])
        else:
            symbols = cognitive_state.symbols
            base = cognitive_state.effective_base

        dev, net_dtype = self.select_bias.device, self.select_bias.dtype
        sym_base = symbols[:, :base].to(self.select_bias)
        B = int(sym_base.shape[0])
        q, displacement = self._query(encoded)
        grid = text_grid.to(dev) if text_grid is not None and text_grid.shape[0] else None

        if self.concept_dim > 0:
            W, inv_norm = self._codebook_weights_and_inv_norm(dev, net_dtype)
            V = min(int(sym_base.shape[1]), int(W.shape[0]))
            if not torch.compiler.is_compiling() and W.numel() > 4_000_000:
                cb = self._codebook_ref()
                logits = _CodebookNormalizedLinear.apply(q, cb, V, inv_norm[:V])
            else:
                logits = _normalized_linear(q, W[:V], inv_norm[:V])
        else:
            V = min(int(sym_base.shape[1]), max(1, self.rows))
            logits = q[:, :V]

        select_w = torch.sigmoid(logits + self.select_bias.to(logits))
        emit_w = torch.sigmoid(logits + self.emit_bias.to(logits))
        evidence = sym_base[:, :V].to(logits)
        previous = getattr(cognitive_state, 'previous', None)
        drive = F.normalize(q, dim=-1) * math.sqrt(self.query_width)
        has_prior = None
        profile = None
        if previous is not None:
            prior = previous[:, :V].to(logits)
            has_prior = prior.ne(0).any(-1).any(-1, keepdim=True)
            contrast_width = min(V, len(native_unit)) if (native_unit is not None and len(native_unit) > 0) else V
            opened = getattr(cognitive_state, 'opened', None)
            if opened is not None:
                opened_c = opened[:, :contrast_width].to(logits)
                has_opened = opened_c.ne(0).any(-1, keepdim=True).any(-2, keepdim=True)
                now_c = torch.where(has_opened, opened_c, sym_base[:, :contrast_width].to(logits))
            else:
                now_c = sym_base[:, :contrast_width].to(logits)
            prev_c = previous[:, :contrast_width].to(logits)
            denom = torch.maximum(
                now_c.flatten(1).norm(dim=-1, keepdim=True),
                prev_c.flatten(1).norm(dim=-1, keepdim=True),
            ).clamp_min(1e-8)
            change = (now_c - prev_c).flatten(1).norm(dim=-1, keepdim=True) / denom
            n_bands = 32 if self.use_sigma_pi else self.pressure.shape[0]
            bands = torch.arange(n_bands, device=q.device, dtype=q.dtype)
            location = (change * (0.5 * (len(bands) - 1))).clamp_max(len(bands) - 1)
            profile = (1 - (location - bands).abs()).clamp_min(0)
        if self.use_sigma_pi:
            from LookNetwork import sigma_pi_read
            prev_out = sigma_pi_read(self.previous_band_sp, drive).to(logits) * 4.0
            prev_logit = prev_out[:, :1]
            if profile is not None:
                prev_logit = prev_logit + (profile * prev_out[:, 1:]).sum(-1, keepdim=True)
        else:
            prev_logit = F.linear(drive, self.previous_gain[None])
            if profile is not None:
                prev_logit = prev_logit + (profile * F.linear(drive, self.previous_band)).sum(-1, keepdim=True)
        strength = torch.tanh(prev_logit).to(logits)
        previous_gain = torch.where(strength >= 0, strength, -strength)
        if previous is not None:
            # A vivid current observation can obscure a faint retained one.
            # The same cognitive state controls the two sources independently.
            # A source gain measures strength, never a sign change of a
            # two-lane symbol. Combine clamped sources smoothly via probabilistic
            # union so a large current signal does not hit a hard clamp wall.
            if self.use_sigma_pi:
                from LookNetwork import sigma_pi_read
                cur_out = sigma_pi_read(self.current_band_sp, drive).to(logits) * 4.0
                cur_logit = cur_out[:, :1] + (profile * cur_out[:, 1:]).sum(-1, keepdim=True)
            else:
                cur_logit = (F.linear(drive, self.current_gain[None])
                             + (profile * F.linear(drive, self.current_band)).sum(-1, keepdim=True))
            shift = torch.tanh(cur_logit).to(logits)
            current_gain = 1 + shift * has_prior
            cur_ev = (current_gain[..., None] * evidence.clamp(0.0, 1.0)).clamp_max(1.0)
            prev_ev = (previous_gain[..., None] * prior.clamp(0.0, 1.0)).clamp_max(1.0)
            # Counting the same percept twice amplifies shared parts and
            # can make a letter win over its whole. The existing first
            # contrast band measures overlap. Other bands retain union.
            repeat = profile[:, 0, None, None] * has_prior[..., None]
            evidence = _combine_evidence(cur_ev, prev_ev, repeat)
        sym_for, sym_against = evidence.clamp(0.0, 1.0).unbind(-1)
        selected = torch.stack((sym_for * select_w, sym_against * select_w), dim=-1)
        proposed = torch.stack((emit_w, torch.zeros_like(emit_w)), dim=-1)
        if native_unit is None:
            motor_concepts = (selected + proposed).clamp(0., 1.)
        else:
            # A unit of proposed percept presence is the Sigma's learned
            # response to that presence. Treating a probability as a raw
            # conceptual amplitude can invert a half-present word to hundreds.
            K = min(V, len(native_unit))
            proposed = torch.cat((native_unit[None, :K].to(selected) * emit_w[:, :K, None],
                                  proposed[:, K:]), 1)
            # Selection and emission at an observed concept are drives to
            # the same reading. A newly proposed upper concept needs its own
            # reading: its inverse constraint would otherwise retract lower
            # evidence that it did not select.
            upper = torch.arange(V, device=selected.device) >= K
            new_upper = upper[None] & ~selected.ne(0).any(-1)
            current = (selected + proposed.masked_fill(new_upper[..., None], 0.)).clamp(0., 1.)
            novel = proposed.masked_fill(~new_upper[..., None], 0.)
            motor_concepts = torch.stack((current, novel), dim=2)

        stroke_where = self._cursor(displacement, grid, count, capacity)
        pressure = q.new_ones(B, 1)
        if profile is not None:
            if self.use_sigma_pi:
                from LookNetwork import sigma_pi_read
                pres_out = sigma_pi_read(self.pressure_sp, drive).to(q) * 4.0
                adjustment = 1.5 * torch.tanh((profile * pres_out).sum(-1, keepdim=True))
            else:
                adjustment = 1.5 * torch.tanh((profile * F.linear(drive, self.pressure)).sum(-1, keepdim=True))
            raw_pressure = 1 + adjustment
            # Keep a tiny 1e-4 floor during training so spelling_scores preserves the
            # stroke's word direction (avoiding the uniform-1/P sign-flip trap at exact 0),
            # while emitting exact 0.0 silence at eval when raw_pressure <= 0.
            floor = 1e-4 if self.training else 0.0
            clamped = raw_pressure.clamp_min(floor)
            leaky = clamped + 0.05 * ((raw_pressure - clamped) - (raw_pressure - clamped).detach())
            pressure = torch.where(has_prior, leaky, pressure)
        if return_pressure:
            return motor_concepts, stroke_where, pressure
        return motor_concepts, stroke_where

    def forward(self, cognitive_state, *, encoded, count=None, capacity=1, text_grid=None, native_unit=None, return_pressure=False):
        return self.project_concepts(cognitive_state, encoded=encoded, count=count,
                                     capacity=capacity, text_grid=text_grid, native_unit=native_unit, return_pressure=return_pressure)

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

    def stroke(self, owner, cognitive_state, *, encoded, count=None, capacity=1, acting=None,
               text_grid=None, articulation=None):
        """Render one motor brush stroke ``(percepts [B,1,A], activity
        [B,1,A], where [B,1,W])``, for the rows ``acting`` and for no
        other."""
        proposal = self.propose(owner, cognitive_state, encoded=encoded, count=count,
                                capacity=capacity, text_grid=text_grid)
        from Salience import imagine
        down, = imagine(owner, (proposal[0],), present_only=(True,))
        return self.express(owner, down, proposal[1:], acting=acting, articulation=articulation)

    def propose(self, owner, cognitive_state, *, encoded, count, capacity, text_grid, active=None):
        rows = range(len(owner.basic_percepts.index))
        native_unit = self._native_unit(owner, rows)
        selected = None
        from HostReads import free
        if active is not None and free(active):
            selected = active.nonzero().flatten()
            if count is not None:
                count = count.index_select(0, selected)
            def take(x):
                return None if x is None else x.index_select(0, selected)
            cognitive_state = cognitive_state._replace(
                symbols=take(cognitive_state.symbols), previous=take(cognitive_state.previous),
                opened=take(cognitive_state.opened))
            encoded = encoded._replace(fields=take(encoded.fields), proprio=take(encoded.proprio))
        motor_concepts, stroke_where, pressure = self(
            cognitive_state,
            encoded=encoded,
            count=count,
            capacity=capacity,
            text_grid=text_grid,
            native_unit=native_unit, return_pressure=True,
        )
        n_vectors = int(owner.nVectors)
        V = int(motor_concepts.shape[1])
        if V < n_vectors:
            motor_concepts = F.pad(motor_concepts, (0, 0, 0, 0, 0, n_vectors - V))
        elif V > n_vectors:
            motor_concepts = motor_concepts[:, :n_vectors]
        if self.sparse is not None:
            # One reading per lane on the synchronous field.
            motor_concepts = motor_concepts.sum(2, keepdim=True).clamp(0, 1)
        if selected is not None:
            def expand(x):
                return x.new_zeros(len(active), *x.shape[1:]).index_copy(0, selected, x)
            motor_concepts, stroke_where, pressure = map(expand, (motor_concepts, stroke_where, pressure))
        return motor_concepts.transpose(0, 1), stroke_where, pressure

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
