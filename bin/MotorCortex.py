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


class MotorNetwork(nn.Module):
    """``act``'s own network: from the round's shared encoding
    (:class:`LookNetwork.Encoded`), the canvas cursor and the live symbols
    it weighs, the stroke. Its first layer is its own: ``first`` over the
    fields' summaries and a projection of each other part of the encoding.
    The projections of the binding seats (``tail_proj``), of the STM
    embedding (``stm_proj``) and of proprioception's rows
    (``proprio_proj``), on which the place of its own last stroke lies,
    start at zero, so the stroke is that of a network without them until
    they are trained. ``encoding`` is the shared encoding
    (:class:`LookNetwork.SharedEncoding`) whose widths size that layer."""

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

        self.first = nn.Linear(encoding.fields_width, self.width, device=device, dtype=dtype)
        self.tail_proj = nn.Linear(8, self.width, bias=False, device=device, dtype=dtype)
        nn.init.zeros_(self.tail_proj.weight)
        self.stm_proj = None
        if int(encoding.stm_width) > 0:
            self.stm_proj = nn.Linear(int(encoding.stm_width), self.width, bias=False, device=device, dtype=dtype)
            nn.init.zeros_(self.stm_proj.weight)
        # Proprioception's rows, one value each: the record of the last
        # round, with the place of the network's own last stroke, and what
        # Attention wrote this round.
        self.proprio_proj = nn.Linear(encoding.proprio_width, self.width, bias=False, device=device, dtype=dtype)
        nn.init.zeros_(self.proprio_proj.weight)
        self.cursor_proj = nn.Linear(4, self.width, bias=False, device=device, dtype=dtype)
        self.second = nn.Linear(self.width, self.width, device=device, dtype=dtype)
        self.emit_query = nn.Linear(
            self.width,
            self.concept_dim if self.concept_dim > 0 else max(1, self.rows),
            bias=(self.concept_dim == 0),
            device=device,
            dtype=dtype,
        )
        self.select_bias = nn.Parameter(self.first.weight.new_full((1,), 3.0))
        self.emit_bias = nn.Parameter(self.first.weight.new_full((1,), -10.0))
        # The summary of the priming trace does not identify the prior
        # observation. Let the motor query weight that field in the same
        # symbol basis. Start at the current field for existing checkpoints.
        self.previous_gain = nn.Parameter(self.first.weight.new_zeros(self.width))
        self.current_gain = nn.Parameter(self.first.weight.new_zeros(self.width))
        self.where_head = nn.Linear(self.width, WHERE_WIRES, device=device, dtype=dtype)
        nn.init.zeros_(self.where_head.weight)
        nn.init.zeros_(self.where_head.bias)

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
        current = self.state_dict()
        for name, target in current.items():
            key = prefix + name
            value = state_dict.get(key)
            if value is None or value.shape != target.shape or value.dtype != target.dtype:
                state_dict[key] = target.detach().clone()
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def adopt_checkpoint(self, state, prefix):
        """Bring a saved ``first`` layer, which read the symbols' own
        summary, to the shared encoding's fields in ``state`` (changed in
        place): the symbols' centroids and masses keep their weights, and
        the trace's start at zero."""
        key = prefix + 'first.weight'
        saved, D = state.get(key), self.concept_dim
        if (not torch.is_tensor(saved) or D <= 0 or saved.shape != (self.width, 2 * D + 2)
                or self.first.in_features != 4 * D + 4):
            return
        wide = saved.new_zeros((self.width, 4 * D + 4))
        wide[:, :2 * D] = saved[:, :2 * D]
        wide[:, 4 * D:4 * D + 2] = saved[:, 2 * D:]
        state[key] = wide

    @staticmethod
    def _cursor_features(count, capacity, batch, device, dtype):
        """Smooth normalized canvas cursor features ``[B, 4]``."""
        cap = float(max(1, int(capacity)))
        if count is None:
            c = torch.zeros((batch,), device=device, dtype=dtype)
        else:
            c = count.reshape(-1)[:batch].to(device=device, dtype=dtype)
        frac = c.clamp(0.0, cap) / cap
        phase = frac * math.pi
        return torch.stack((frac, torch.sin(phase), torch.cos(phase), (c > 0).to(dtype)), dim=-1)

    def project_concepts(self, cognitive_state, *, encoded, count=None, capacity=1, text_grid=None,
                         native_unit=None):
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

        w_ref = self.first.weight
        dev, net_dtype = w_ref.device, w_ref.dtype
        like = dict(device=dev, dtype=net_dtype)
        sym_base = symbols[:, :base].to(**like)
        B = int(sym_base.shape[0])

        hidden = self.first(encoded.fields.to(**like))
        hidden = hidden + self.tail_proj(encoded.tail.to(**like))
        grid = None
        if text_grid is not None and text_grid.shape[0] > 0:
            grid = text_grid.to(device=dev)
        hidden = hidden + self.proprio_proj(encoded.proprio.to(**like))
        if self.stm_proj is not None:
            stm = encoded.stm if self.shared_gradient else encoded.stm.detach()
            hidden = hidden + self.stm_proj(stm.to(**like))
        hidden = hidden + self.cursor_proj(self._cursor_features(count, capacity, B, dev, net_dtype))
        h = F.relu(self.second(F.relu(hidden)))

        if self.concept_dim > 0:
            W, inv_norm = self._codebook_weights_and_inv_norm(dev, net_dtype)
            V = min(int(sym_base.shape[1]), int(W.shape[0]))
            q = self.emit_query(h)
            if not torch.compiler.is_compiling() and W.numel() > 4_000_000:
                cb = self._codebook_ref()
                logits = _CodebookNormalizedLinear.apply(q, cb, V, inv_norm[:V])
            else:
                logits = _normalized_linear(q, W[:V], inv_norm[:V])
        else:
            V = min(int(sym_base.shape[1]), max(1, self.rows))
            logits = self.emit_query(h)[:, :V]

        select_w = torch.sigmoid(logits + self.select_bias.to(logits))
        emit_w = torch.sigmoid(logits + self.emit_bias.to(logits))
        evidence = sym_base[:, :V].to(logits)
        previous = getattr(cognitive_state, 'previous', None)
        if previous is not None:
            # A vivid current observation can obscure a faint retained one.
            # The same cognitive state controls the two sources independently.
            current_gain = 1 + torch.tanh(F.linear(h, self.current_gain[None])).to(logits)
            previous_gain = torch.tanh(F.linear(h, self.previous_gain[None])).to(logits)
            evidence = current_gain[..., None] * evidence + previous_gain[..., None] * previous[:, :V].to(logits)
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
        offset = self.where_head(h)
        if grid is not None and grid.shape[0] > 1:
            # Express a learned displacement in address steps. Ladder wire
            # pitch varies with the capacity of the address registry.
            pitch = (grid[1] - grid[0]).float().norm() / math.sqrt(WHERE_WIRES)
            offset = offset.to(grid_fallback) * pitch
        stroke_where = grid_fallback + offset
        return motor_concepts, stroke_where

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
            unit = self.first.weight.new_ones((len(rows), 1, 1))
            unit_lanes = torch.stack((unit, torch.zeros_like(unit)), dim=-1)
            native_unit = owner.order_zero_field(unit_lanes, rows, range(sigma.nOutput))[:, 0, 0]
        else:
            native_unit = self.first.weight.new_zeros((sigma.nOutput, 2))
        motor_concepts, stroke_where = self.project_concepts(
            cognitive_state,
            encoded=encoded,
            count=count,
            capacity=capacity,
            text_grid=text_grid,
            native_unit=native_unit,
        )
        n_vectors = int(owner.nVectors)
        V = int(motor_concepts.shape[1])
        if V < n_vectors:
            motor_concepts = F.pad(motor_concepts, (0, 0, 0, 0, 0, n_vectors - V))
        elif V > n_vectors:
            motor_concepts = motor_concepts[:, :n_vectors]
        lit = reverse(owner, motor_concepts.transpose(0, 1), rows, charted=True, present_only=True)
        percepts, strength = strongest(rows, lit.amax(2))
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
