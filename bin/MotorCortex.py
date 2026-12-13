"""Motor cortex buffer and ``act``'s own network.

``act`` reads cognition and STM and forms the stroke: what to write and
where. Each ``act()`` runs :class:`MotorNetwork` over the round's shared
encoding (:class:`LookNetwork.Encoded`: the fields' summaries, the binding
seats, proprioception's rows and the STM embedding) and the live symbolic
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
    _PROJECTION_TILE_ELEMENTS,
    _normalized_linear,
)


def empty_canvas(batch, capacity, attended_width, where_wires=WHERE_WIRES, *, device, dtype):
    """Allocate an empty motor-cortex brush-stroke canvas ``(percepts, activity, where, count)``."""
    B = int(batch)
    C = max(1, int(capacity))
    A = max(1, int(attended_width))
    W = int(where_wires)
    return (
        torch.full((B, C, A), -1, dtype=torch.long, device=device),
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


def _complete_activity(sigma, activity, dense_stroke):
    """Complete the sparse motor inverse on percepts lacking a sparse read.

    Remove the known contribution in the candidate basis before solving
    for the remaining sensory coordinates. With no occupied slots this
    reduces to the full candidate inverse.
    """
    from CandidateField import reverse
    count = activity.shape[0]
    # The held pivots are only a subset of the sparse inverse. Retain
    # every native input read by the table, including off-diagonal ones.
    sources = sigma.owner_table().flatten()
    destinations = torch.where((sources >= 0) & (sources < count), sources, count)
    held = torch.zeros(count + 1, dtype=torch.bool, device=sources.device).scatter_(0, destinations, True)[:count]
    weights = F.normalize(sigma.candidate_weight[:, :count], dim=0)
    known = torch.where(held[:, None], activity.clamp(0, 1), 0.)
    explained = F.linear(known.T.to(weights), weights).to(dense_stroke)
    # Sparse and dense activations can differ in magnitude, or one can
    # be absent. Subtract only their common component. Subtracting a
    # sparse estimate from zero would invent negative candidate evidence.
    signed = dense_stroke[..., 0] - dense_stroke[..., 1]
    overlap = (signed * explained).sum(-1, keepdim=True)
    energy = explained.square().sum(-1, keepdim=True)
    share = (overlap / energy.clamp_min(1e-8)).clamp(0, 1)
    residual = torch.stack((dense_stroke[..., 0] - share * explained,
                            dense_stroke[..., 1]), -1)
    extra = reverse(sigma, residual, count, support=~held)
    return torch.where(held[:, None], activity, extra.to(activity))


class MotorNetwork(nn.Module):
    """One or two Sigma-Pi layers over cognition and the shared STM read.

    The final layer emits the concept query and the stroke displacement.
    The query weighs live symbols, with the same geometry as the shared
    encoding. Neither the canvas contents nor a second sensory read enters
    the network. The cursor places the stroke on the output grid.
    """

    def __init__(self, rows, width, *, encoding, concept_dim=0, codebook=None, device=None, dtype=None):
        super().__init__()
        from util import TheXMLConfig
        #: Whether ``act``'s losses train the shared STM embedding.
        self.shared_gradient = bool(TheXMLConfig.get('architecture.sharedEncodingGradient', default=True))
        self.rows = int(rows)
        self.width = int(width)
        self.concept_dim = int(concept_dim)
        self._codebook_ref = None if codebook is None else weakref.ref(codebook)
        self._codebook_cache = None

        depth = TheXMLConfig.get('architecture.motorLayers', default=1)
        if str(depth) not in ('1', '2'):
            raise ValueError('architecture.motorLayers must be 1 or 2')
        depth = int(depth)
        self.fields_width = encoding.fields_width
        self.query_width = self.concept_dim or max(1, self.rows)
        self.stages = nn.ModuleList()
        inputs = self.fields_width + 8 + encoding.proprio_width + encoding.stm_width
        self.four_lane = int(TheXMLConfig.get('architecture.sigmaPiVersion', default=4)) >= 4
        for i in range(depth):
            last = i == depth - 1
            outputs = self.query_width + WHERE_WIRES if last else self.width
            if self.four_lane:
                from SigmaPi4 import SigmaPi4Layer
                layer = SigmaPi4Layer(inputs, self.width, outputs, reduce_output=last)
            else:
                from Layers import SigmaPiLayer
                layer = SigmaPiLayer(inputs, self.width, outputs)
            self.stages.append(layer)
            inputs = outputs

        # Keep the extra input channels silent until the first update,
        # without zeroing a Pi membership (abs has zero derivative there).
        self.tail_scale = nn.Parameter(torch.zeros(8))
        self.proprio_scale = nn.Parameter(torch.zeros(encoding.proprio_width))
        self.stm_scale = nn.Parameter(torch.zeros(encoding.stm_width))
        self.select_bias = nn.Parameter(torch.full((1,), 3.0))
        self.emit_bias = nn.Parameter(torch.full((1,), -10.0))
        # Temporal contrast is measured in unit-normalized candidate
        # coordinates. All receptive fields start at neutral pressure.
        self.pressure = nn.Parameter(torch.zeros(32, self.query_width))
        self.previous_gain = nn.Parameter(torch.zeros(self.query_width))
        self.current_gain = nn.Parameter(torch.zeros(self.query_width))
        self.where_scale = nn.Parameter(torch.zeros(WHERE_WIRES))
        self.where_bias = nn.Parameter(torch.zeros(WHERE_WIRES))
        self.to(device=device, dtype=dtype)

    def clear_caches(self):
        """Release cached codebook weights and inverse norms."""
        self._codebook_cache = None

    def _codebook_weights_and_inv_norm(self, device, dtype):
        cb = self._codebook_ref() if self._codebook_ref is not None else None
        if cb is None or getattr(cb, 'W', None) is None:
            raise RuntimeError('MotorNetwork geometry mode requires an active codebook')
        raw_W = cb.W[:self.rows].detach()
        dev_type = device.type if hasattr(device, 'type') else str(device).split(':', 1)[0]
        bf16 = (dtype == torch.bfloat16) or (
            torch.is_autocast_enabled(dev_type)
            and torch.get_autocast_dtype(dev_type) == torch.bfloat16
        )
        bank_dtype = raw_W.dtype if (bf16 and raw_W.numel() > _PROJECTION_TILE_ELEMENTS) else dtype
        if torch.compiler.is_compiling():
            W = raw_W.to(device=device, dtype=bank_dtype)
            inv_norm = raw_W.norm(dim=-1).clamp_min(1e-12).reciprocal().to(device=device, dtype=dtype)
            return W, inv_norm
        key = (raw_W.data_ptr(), getattr(raw_W, '_version', None), device, dtype)
        cached = self._codebook_cache
        if cached is not None and cached[0] == key:
            return cached[1], cached[2]
        W = raw_W.to(device=device, dtype=bank_dtype)
        inv_norm = raw_W.norm(dim=-1).clamp_min(1e-12).reciprocal().to(device=device, dtype=dtype)
        cached_W = W.clone() if (W.numel() <= 4_000_000 and W is raw_W and bank_dtype == dtype) else W
        self._codebook_cache = (key, cached_W, inv_norm)
        return cached_W, inv_norm

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        self.adopt_checkpoint(state_dict, prefix)
        current = self.state_dict()
        for name, target in current.items():
            key = prefix + name
            value = state_dict.get(key)
            if value is None or value.shape != target.shape or value.dtype != target.dtype:
                state_dict[key] = target.detach().clone()
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def adopt_checkpoint(self, state, prefix):
        """Retire the dense motor trunk. Its weights are not Pi memberships."""
        retired = ('first.', 'second.', 'tail_proj.', 'proprio_proj.', 'stm_proj.',
                   'cursor_proj.', 'emit_query.', 'where_head.', 'stroke_proj.')
        for key in tuple(state):
            if key.startswith(prefix) and key[len(prefix):].startswith(retired):
                del state[key]

    def _query(self, encoded):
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

    def project_concepts(self, cognitive_state, *, encoded, count=None, capacity=1, text_grid=None,
                         native_unit=None, return_pressure=False):
        """Map live symbols into weighted concept activations ``[B, V, 2]``
        and ``.where``. ``encoded``: the round's shared encoding
        (:class:`LookNetwork.Encoded`), of which the fields' summaries, the
        binding seats, proprioception's rows and the STM embedding are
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
        strength = torch.tanh(F.linear(drive, self.previous_gain[None])).to(logits)
        previous_gain = torch.where(strength >= 0, strength, -strength)
        if previous is not None:
            # A vivid current observation can obscure a faint retained one.
            # The same cognitive state controls the two sources independently.
            # A source gain measures strength, never a sign change of a
            # two-lane symbol. A negative first update used to send every
            # retained-only row below the clamp and destroy its gradient.
            # Choose the right derivative of magnitude at the silent start.
            prior = previous[:, :V].to(logits)
            shift = torch.tanh(F.linear(drive, self.current_gain[None])).to(logits)
            current_gain = 1 + shift * prior.ne(0).any(-1).any(-1, keepdim=True)
            evidence = current_gain[..., None] * evidence + previous_gain[..., None] * prior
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

        if grid is not None:
            if count is None:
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
        dense = getattr(cognitive_state, 'candidates', None)
        pressure = q.new_ones(B, 1)
        if dense is not None:
            now, delayed = dense.to(logits).unbind(1)
            # A signed change of source strength and a decision to make
            # a quieter stroke are independent. Use overlapping radial
            # features of the change in the two observations, multiplied
            # by the same Sigma-Pi query as the other source gains.
            change = (now - delayed).flatten(1).norm(dim=-1, keepdim=True)
            bands = torch.arange(self.pressure.shape[0], device=q.device, dtype=q.dtype)
            # Piecewise linear interpolation keeps an update local to
            # adjacent distances. Softmax tails leaked a gradient into
            # every band, even during an exact repeat.
            location = (change * math.sqrt(now.shape[1])).clamp_max(len(bands) - 1)
            profile = (1 - (location - bands).abs()).clamp_min(0)
            adjustment = (profile * F.linear(drive, self.pressure)).sum(-1, keepdim=True)
            pressure = (1 + adjustment).clamp_min(0)
            query = q if q.shape[1] >= now.shape[1] else q.repeat(1, math.ceil(now.shape[1] / q.shape[1]))
            weight = torch.sigmoid(query[:, :now.shape[1]] + self.select_bias)
            shift = torch.tanh(F.linear(drive, self.current_gain[None])).to(logits)
            gain = 1 + shift * delayed.ne(0).any(-1).any(-1, keepdim=True)
            stroke = (gain[..., None] * now + previous_gain[..., None] * delayed) * weight[..., None]
            if native_unit is not None:
                stroke = torch.stack((stroke, torch.zeros_like(stroke)), 2)
            motor_concepts = torch.cat((motor_concepts, stroke), 1)
        if return_pressure:
            return motor_concepts, stroke_where, pressure
        return motor_concepts, stroke_where

    def forward(self, cognitive_state, *, encoded, count=None, capacity=1, text_grid=None, native_unit=None, return_pressure=False):
        return self.project_concepts(cognitive_state, encoded=encoded, count=count,
                                     capacity=capacity, text_grid=text_grid, native_unit=native_unit, return_pressure=return_pressure)

    def stroke(self, owner, cognitive_state, *, encoded, count=None, capacity=1, acting=None,
               text_grid=None):
        """Render one motor brush stroke ``(percepts [B,1,A], activity
        [B,1,A], where [B,1,W])``, for the rows ``acting`` and for no
        other."""
        from Salience import reverse
        from SentenceAttends import strongest

        rows = range(len(owner.basic_percepts.index))
        sigma = owner.install_order_zero()
        if len(rows):
            unit = self.select_bias.new_ones((len(rows), 1, 1))
            unit_lanes = torch.stack((unit, torch.zeros_like(unit)), dim=-1)
            native_unit = owner.order_zero_field(unit_lanes, rows, range(sigma.nOutput))[:, 0, 0]
        else:
            native_unit = self.select_bias.new_zeros((sigma.nOutput, 2))
        motor_concepts, stroke_where, pressure = self(
            cognitive_state,
            encoded=encoded,
            count=count,
            capacity=capacity,
            text_grid=text_grid,
            native_unit=native_unit, return_pressure=True,
        )
        n_vectors = int(owner.nVectors)
        if getattr(cognitive_state, 'candidates', None) is not None:
            dense_stroke = motor_concepts[:, n_vectors:, 0]
        V = int(motor_concepts.shape[1])
        if V < n_vectors:
            motor_concepts = F.pad(motor_concepts, (0, 0, 0, 0, 0, n_vectors - V))
        elif V > n_vectors:
            motor_concepts = motor_concepts[:, :n_vectors]
        lit = reverse(owner, motor_concepts.transpose(0, 1), rows, charted=True, present_only=True)
        activity = lit.amax(2)
        if getattr(cognitive_state, 'candidates', None) is not None:
            activity = _complete_activity(sigma, activity, dense_stroke)
        percepts, strength = strongest(rows, activity)
        # Keep the chosen addresses even at zero pressure. The cursor and
        # time band record an executed stroke independently of its intensity.
        strength = strength * pressure.to(strength)
        if acting is not None:
            act_mask = acting.reshape(-1).bool().to(percepts.device)
            percepts = torch.where(act_mask[:, None], percepts, -1)
            strength = torch.where(act_mask[:, None], strength, 0)
            stroke_where = torch.where(act_mask[:, None], stroke_where.to(percepts.device), 0)
        return percepts[:, None, :], strength[:, None, :].to(motor_concepts.dtype), stroke_where[:, None, :]


def install(model):
    """Install ``model.motor_network``, ``act``'s own network."""
    from util import TheXMLConfig

    model.motor_network = None
    owner = model._concept_owner() if hasattr(model, '_concept_owner') else None
    if owner is None or not hasattr(owner, 'similarity_codebook') or not model.attention_budget:
        return
    encoding = getattr(model, 'shared_encoding', None)
    if encoding is None:
        return
    width = int(TheXMLConfig.get('architecture.requestReadWidth'))
    device = owner.similarity_codebook.W.device
    with torch.random.fork_rng(devices=[]):
        model.motor_network = MotorNetwork(
            int(owner.nVectors),
            width,
            encoding=encoding,
            concept_dim=int(owner.concept_dim),
            codebook=owner.similarity_codebook,
            device='cpu',
        ).to(device)
