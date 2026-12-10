"""Motor cortex buffer and learned symbol-to-motor projection (act()).

``act()`` is a client of live symbols (:class:`CognitiveState`): rather than
speaking a stored STM tree, each ``act()`` invocation runs :class:`MotorNetwork`
over the live symbolic activation state (both base symbols and reserved
``bind`` / ``dequeue`` tail seats) and paints one brush stroke into the
accumulating motor-cortex canvas. At sentence close, that accumulated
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
from RequestRead import (
    _CodebookNormalizedLinear,
    _PROJECTION_TILE_ELEMENTS,
    _centroid,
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
        torch.zeros((B, C, W), dtype=dtype, device=device),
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
    """Learned projection from live :class:`CognitiveState` symbols into motor cortex."""

    def __init__(self, rows, width, *, concept_dim=0, codebook=None, device=None, dtype=None):
        super().__init__()
        self.rows = int(rows)
        self.width = int(width)
        self.concept_dim = int(concept_dim)
        self._codebook_ref = None if codebook is None else weakref.ref(codebook)
        self._codebook_cache = None

        symbol_in = (2 * self.concept_dim + 2) if self.concept_dim > 0 else (2 * max(1, self.rows))
        self.first = nn.Linear(symbol_in, self.width, device=device, dtype=dtype)
        self.tail_proj = nn.Linear(8, self.width, bias=False, device=device, dtype=dtype)
        nn.init.zeros_(self.tail_proj.weight)
        self.where_in_proj = nn.Linear(WHERE_WIRES, self.width, bias=False, device=device, dtype=dtype)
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

    def encode_symbols(self, symbols):
        """Encode ``[B, V, 2]`` live symbol activations without detaching."""
        if self.concept_dim > 0:
            W, inv_norm = self._codebook_weights_and_inv_norm(symbols.device, symbols.dtype)
            B = int(symbols.shape[0])
            V = min(int(symbols.shape[1]), int(W.shape[0]))
            w = symbols[:, :V].permute(2, 0, 1)                                # [2, B, V]
            mass = w.sum(-1)                                                   # [2, B]
            scaled = (w / mass.clamp_min(1.0)[..., None]) * inv_norm[:V][None, None, :]
            centroids = _centroid(scaled.reshape(2 * B, V), W[:V]).reshape(2, B, self.concept_dim)
            return torch.cat((centroids.permute(1, 0, 2).flatten(1), torch.log1p(mass.clamp_min(0.0).T)), dim=-1)
        B = int(symbols.shape[0])
        target_rows = max(1, self.rows)
        sym = symbols[:, :target_rows]
        if sym.shape[1] < target_rows:
            sym = F.pad(sym, (0, 0, 0, target_rows - sym.shape[1]))
        return sym.reshape(B, 2 * target_rows)

    @staticmethod
    def _tail_features(cognitive_state, device, dtype):
        """Non-detached ``[B, 8]`` summary over reserved ``bind`` + ``compile`` tail seats."""
        B = int(cognitive_state.symbols.shape[0])
        parts = []
        for slice_t in (cognitive_state.bind_slice, cognitive_state.compile_slice):
            if int(slice_t.shape[1]) > 0:
                s = slice_t.to(device=device, dtype=dtype)
                parts.append(s.mean(dim=1))
                parts.append(s.amax(dim=1))
            else:
                z = torch.zeros((B, 2), device=device, dtype=dtype)
                parts.append(z)
                parts.append(z)
        return torch.cat(parts, dim=-1)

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

    def project_concepts(self, cognitive_state, *, where=None, count=None, capacity=1, text_grid=None):
        """Map live symbols into weighted concept activations ``[B, V, 2]`` and ``.where``."""
        if torch.is_tensor(cognitive_state):
            symbols = cognitive_state
            base = int(symbols.shape[1])
            has_tail = False
            tail_feats = None
        else:
            symbols = cognitive_state.symbols
            base = cognitive_state.effective_base
            has_tail = (int(cognitive_state.bind_slots) > 0) or (int(cognitive_state.compile_slots) > 0)
            tail_feats = None

        w_ref = self.first.weight
        dev, net_dtype = w_ref.device, w_ref.dtype
        sym_base = symbols[:, :base].to(device=dev, dtype=net_dtype)
        B = int(sym_base.shape[0])

        sym_feats = self.encode_symbols(sym_base).to(device=dev, dtype=net_dtype)
        hidden = self.first(sym_feats)
        if has_tail:
            tail_feats = self._tail_features(cognitive_state, dev, net_dtype)
            hidden = hidden + self.tail_proj(tail_feats)
        where_wires = None
        valid_where = None
        grid = None
        if text_grid is not None and text_grid.shape[0] > 0:
            grid = text_grid.to(device=dev, dtype=net_dtype)
        if where is not None:
            if where.shape[-1] == WHERE_WIRES:
                where_wires = where[:, 0, :] if where.ndim > 2 else where
                where_wires = where_wires.to(device=dev, dtype=net_dtype)
                valid_where = where_wires.ne(0).any(-1)
            elif where.shape[-1] == 2 and grid is not None:
                w_span = where[:, 0, :] if where.ndim > 2 else where
                valid_where = (w_span[:, 0] >= 0).to(dev)
                idx = w_span[:, 0].to(device=dev, dtype=torch.long).clamp(0, grid.shape[0] - 1)
                where_wires = torch.where(valid_where[:, None], grid.index_select(0, idx), 0.0)
        if where_wires is not None:
            hidden = hidden + self.where_in_proj(where_wires)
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
        sym_for = sym_base[:, :V, 0].to(logits).clamp(0.0, 1.0)
        sym_against = sym_base[:, :V, 1].to(logits).clamp(0.0, 1.0)
        motor_for = (sym_for * select_w + emit_w).clamp(0.0, 1.0)
        motor_against = (sym_against * select_w).clamp(0.0, 1.0)
        motor_concepts = torch.stack((motor_for, motor_against), dim=-1)

        if grid is not None:
            if count is None:
                c_idx = torch.zeros((B,), dtype=torch.long, device=dev)
            else:
                stride = max(1, min(4, int(grid.shape[0]) // max(1, int(capacity))))
                c_idx = (count.reshape(-1)[:B].to(device=dev, dtype=torch.long) * stride).clamp(0, grid.shape[0] - 1)
            grid_fallback = grid.index_select(0, c_idx)
        else:
            grid_fallback = torch.zeros((B, WHERE_WIRES), device=dev, dtype=net_dtype)
        if where_wires is not None:
            base_where = torch.where(valid_where[:, None], where_wires, grid_fallback)
        else:
            base_where = grid_fallback
        stroke_where = base_where + self.where_head(h)
        return motor_concepts, stroke_where

    def stroke(self, owner, cognitive_state, *, where=None, count=None, capacity=1, acting=None, text_grid=None):
        """Render one motor brush stroke ``(percepts [B,1,A], activity [B,1,A], where [B,1,W])``."""
        from Salience import reverse
        from SentenceAttends import strongest

        motor_concepts, stroke_where = self.project_concepts(
            cognitive_state,
            where=where,
            count=count,
            capacity=capacity,
            text_grid=text_grid,
        )
        n_vectors = int(owner.nVectors)
        V = int(motor_concepts.shape[1])
        if V < n_vectors:
            motor_concepts = F.pad(motor_concepts, (0, 0, 0, n_vectors - V))
        elif V > n_vectors:
            motor_concepts = motor_concepts[:, :n_vectors]
        rows = range(len(owner.basic_percepts.index))
        lit = reverse(owner, motor_concepts.transpose(0, 1).unsqueeze(2), rows, charted=True, present_only=True)  # [R, B, 1]
        percepts, strength = strongest(rows, lit.squeeze(2))                                   # [B, A]
        if acting is not None:
            act_mask = acting.reshape(-1).bool().to(percepts.device)
            percepts = torch.where(act_mask[:, None], percepts, -1)
            strength = torch.where(act_mask[:, None], strength, 0)
            stroke_where = torch.where(act_mask[:, None], stroke_where.to(percepts.device), 0)
        return percepts[:, None, :], strength[:, None, :].to(motor_concepts.dtype), stroke_where[:, None, :].to(motor_concepts.dtype)


def install(model):
    """Install ``model.motor_network`` beside ``request_read`` / ``attention_network``."""
    from util import TheXMLConfig

    model.motor_network = None
    owner = model._concept_owner() if hasattr(model, '_concept_owner') else None
    if owner is None or not hasattr(owner, 'similarity_codebook') or not model.attention_budget:
        return
    width = int(TheXMLConfig.get('architecture.requestReadWidth'))
    device = owner.similarity_codebook.W.device
    with torch.random.fork_rng(devices=[]):
        model.motor_network = MotorNetwork(
            int(owner.nVectors),
            width,
            concept_dim=int(owner.concept_dim),
            codebook=owner.similarity_codebook,
            device='cpu',
        ).to(device)
