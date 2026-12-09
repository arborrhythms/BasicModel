"""Unified single-MLP AttentionNetwork with subjective ``.where`` single-dispatch.

Combines sensory attention (``RequestRead``) and operation selection into one
shared Attention MLP forward pass per round:

1. ``encode_round(cognitive_state, found, place_state, stack)`` runs the single
   Attention MLP over the unified symbolic :class:`CognitiveState`, last look
   place coordinates, and flat STM tree view, producing one shared hidden state
   ``h [B, width]``.
2. ``dispatch_scores(h, tree_key, ...)`` computes scores for every menu row from
   that same ``h`` using both:
   - geometric ``.where`` single-dispatch on the subjective ``+z`` axis
     (``F.linear(rr.where(h_op), where_codes) * op_where_scale``), where
     attending to an operation's ``.where`` location selects its execution and
     attending to ``attend`` directs the sensory field query;
   - the shared hidden-state operator head (``op_head``, ``op_bias``) plus
     associative ``TreeRead.read_scores`` over pending STM prefix nodes.
3. ``sensory_request(h)`` emits the sensory field query ``(ask, where, where_end,
   when)`` from that exact same ``h`` without a second trunk pass.
"""

from __future__ import annotations

import copy
import math
import weakref
from typing import Optional

import torch
from torch import nn
from torch.nn import functional as F


class AttentionNetwork(nn.Module):
    """Unified single-MLP sensory attention and ``.where`` operation dispatcher.

    Holds non-owning ``weakref`` handles to ``request_read``,
    ``operation_layer``, and ``where_registry`` so canonical optimizer parameter
    ownership and ``state_dict`` hierarchies remain duplicate-free.
    """

    def __init__(
        self,
        request_read,
        operation_layer,
        where_registry=None,
        *,
        loop_context_dim: Optional[int] = None,
        max_states: int = 4,
    ):
        super().__init__()
        self.__dict__['_request_read_ref'] = weakref.ref(request_read)
        self.__dict__['_operation_layer_ref'] = weakref.ref(operation_layer)
        self.__dict__['_where_registry_ref'] = (
            None if where_registry is None else weakref.ref(where_registry)
        )

        self.width = int(request_read.width)
        self.d_model = int(operation_layer.d_model)
        if loop_context_dim is None:
            loop_context_dim = int(getattr(operation_layer, 'LOOP_CONTEXT_DIM', 6))
        self.loop_context_dim = int(loop_context_dim)
        self.max_states = max(1, int(max_states))
        self.mtm_hidden = min(32, max(8, self.width // 2))
        self.where_wires = int(request_read.where.out_features)
        menu_rows = getattr(operation_layer, '_menu_rows', None)
        menu_size = int(menu_rows.shape[0]) if torch.is_tensor(menu_rows) and menu_rows.numel() else 1

        # Match device & dtype of request_read without perturbing global RNG.
        ref_param = request_read.first.weight
        self.mtm_slot = nn.Linear(self.d_model + 5, self.mtm_hidden)
        self.mtm_proj = nn.Linear(self.max_states * self.mtm_hidden + 1, self.width, bias=False)
        nn.init.zeros_(self.mtm_proj.weight)
        self.mtm_obj_proj = nn.Linear(self.d_model + 3, self.width, bias=False)
        nn.init.zeros_(self.mtm_obj_proj.weight)
        self.tree_proj = nn.Linear(self.d_model, self.width, bias=False)
        nn.init.zeros_(self.tree_proj.weight)
        self.loop_proj = nn.Linear(self.loop_context_dim, self.width, bias=False)
        nn.init.zeros_(self.loop_proj.weight)
        self.op_head = nn.Parameter(torch.zeros(menu_size, self.width))
        self.op_bias = nn.Parameter(torch.zeros(menu_size))
        self.op_where_scale = nn.Parameter(
            torch.tensor(1.0 / math.sqrt(max(1, self.where_wires)))
        )
        self.to(device=ref_param.device, dtype=ref_param.dtype)

    @property
    def request_read(self):
        ref = self.__dict__.get('_request_read_ref')
        return None if ref is None else ref()

    @property
    def operation_layer(self):
        ref = self.__dict__.get('_operation_layer_ref')
        return None if ref is None else ref()

    @property
    def where_registry(self):
        ref = self.__dict__.get('_where_registry_ref')
        return None if ref is None else ref()

    def bind_registry(self, where_registry):
        """Attach or refresh the non-owning ``WhereRegistry`` reference."""
        self.__dict__['_where_registry_ref'] = (
            None if where_registry is None else weakref.ref(where_registry)
        )

    def __deepcopy__(self, memo):
        cls = self.__class__
        result = cls.__new__(cls)
        memo[id(self)] = result
        nn.Module.__init__(result)
        for attr in ('width', 'd_model', 'loop_context_dim', 'where_wires', 'max_states', 'mtm_hidden'):
            setattr(result, attr, getattr(self, attr))
        for p_name, p in self._parameters.items():
            result._parameters[p_name] = copy.deepcopy(p, memo)
        for m_name, m in self._modules.items():
            result._modules[m_name] = copy.deepcopy(m, memo)
        for b_name, b in self._buffers.items():
            result._buffers[b_name] = copy.deepcopy(b, memo)
        for ref_name in ('_request_read_ref', '_operation_layer_ref', '_where_registry_ref'):
            ref = self.__dict__.get(ref_name)
            target = None if ref is None else ref()
            if target is not None and id(target) in memo:
                target = memo[id(target)]
            result.__dict__[ref_name] = None if target is None else weakref.ref(target)
        return result

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        # Allow checkpoints saved before AttentionNetwork existed (or with a
        # resized menu) to load cleanly under strict=True.
        current = self.state_dict()
        for name, target in current.items():
            key = prefix + name
            value = state_dict.get(key)
            if value is None or value.shape != target.shape or value.dtype != target.dtype:
                state_dict[key] = target.detach().clone()
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    def encode_round(self, cognitive_state, found, place_state=None, stack=None, mtm_state=None, mtm_objects=None):
        """Run the single shared Attention MLP over ``cognitive_state``, STM, and MTM."""
        rr = self.request_read
        if rr is None:
            raise RuntimeError('AttentionNetwork requires an active RequestRead')
        h = rr.encode_cognitive_state(cognitive_state, found, place_state, stack)
        mtm_delta = None
        if mtm_state is not None:
            from Memory import MTMRememberedBuffer
            slot_feats, slot_valid, state_frac = MTMRememberedBuffer.attention_features(mtm_state)
            S = int(slot_feats.shape[1])
            if S < self.max_states:
                pad_n = self.max_states - S
                slot_feats = F.pad(slot_feats, (0, 0, 0, pad_n))
                slot_valid = F.pad(slot_valid, (0, pad_n))
            elif S > self.max_states:
                slot_feats = slot_feats[:, :self.max_states]
                slot_valid = slot_valid[:, :self.max_states]
            slot_feats = slot_feats.to(device=h.device, dtype=h.dtype)
            slot_valid_f = slot_valid.to(device=h.device, dtype=h.dtype)[..., None]
            state_frac = state_frac.to(device=h.device, dtype=h.dtype)
            slot_emb = F.relu(self.mtm_slot(slot_feats)) * slot_valid_f
            mtm_flat = torch.cat((slot_emb.flatten(1), state_frac), dim=-1)
            mtm_delta = self.mtm_proj(mtm_flat)
        if mtm_objects is not None:
            exp_dim = self.d_model + 3
            obj_in = mtm_objects.detach().to(device=h.device, dtype=h.dtype)
            if obj_in.shape[-1] < exp_dim:
                obj_in = F.pad(obj_in, (0, exp_dim - obj_in.shape[-1]))
            elif obj_in.shape[-1] > exp_dim:
                obj_in = obj_in[..., :exp_dim]
            obj_delta = self.mtm_obj_proj(obj_in)
            mtm_delta = obj_delta if mtm_delta is None else (mtm_delta + obj_delta)
        return h if mtm_delta is None else F.relu(h + mtm_delta)

    def sensory_request(self, h):
        """Produce the sensory request ``[V + 2*WHERE + WHEN, B, 2]`` from ``h``."""
        rr = self.request_read
        if rr is None:
            raise RuntimeError('AttentionNetwork requires an active RequestRead')
        return rr(h)

    def operation_where_codes(self, count, *, device, dtype):
        """Static ``[count, WHERE_WIRES]`` codes on the subjective ``+z`` axis."""
        reg = self.where_registry
        if reg is None or not hasattr(reg, 'operation_where_codes'):
            return torch.zeros((int(count), self.where_wires), device=device, dtype=dtype)
        return reg.operation_where_codes(int(count), device=device, dtype=dtype)

    def dispatch_scores(
        self,
        h,
        tree_key,
        *,
        prefix=None,
        loop_context=None,
        delimiter_context=None,
        separate: bool = False,
    ):
        """Score all menu operations from shared attention hidden state ``h``.

        Combines geometric ``.where`` dispatch (matching ``request_read.where``
        queries against each operation's subjective ``+z`` coordinate code) with
        the shared-hidden operator head and associative ``TreeRead.read_scores``.
        """
        rr = self.request_read
        op_layer = self.operation_layer
        if rr is None or op_layer is None:
            raise RuntimeError('AttentionNetwork requires active RequestRead and OperationSelectionLayer')
        R = int(op_layer._menu_rows.shape[0])
        if R == 0:
            return h.new_zeros((h.shape[0], 0))

        key = tree_key.detach() if delimiter_context is None else tree_key.detach() + delimiter_context
        h_base = h.detach() if separate else h
        h_op = h_base + self.tree_proj(key.to(device=h_base.device, dtype=h_base.dtype))
        if loop_context is not None:
            h_op = h_op + self.loop_proj(
                loop_context.detach().to(device=h_op.device, dtype=h_op.dtype)
            )

        if separate:
            w_w = rr.where.weight.detach().to(device=h_op.device, dtype=h_op.dtype)
            w_b = None if rr.where.bias is None else rr.where.bias.detach().to(device=h_op.device, dtype=h_op.dtype)
            where_q = F.linear(h_op, w_w, w_b)
        else:
            where_q = rr.where(h_op.to(device=rr.where.weight.device, dtype=rr.where.weight.dtype))
            where_q = where_q.to(device=h_op.device, dtype=h_op.dtype)

        where_codes = self.operation_where_codes(R, device=h_op.device, dtype=h_op.dtype)
        scores = F.linear(where_q, where_codes) * self.op_where_scale.to(device=h_op.device, dtype=h_op.dtype)

        head_rows = self.op_head.shape[0]
        if R == head_rows:
            head_w, head_b = self.op_head, self.op_bias
        elif R < head_rows:
            head_w, head_b = self.op_head[:R], self.op_bias[:R]
        else:
            head_w = F.pad(self.op_head, (0, 0, 0, R - head_rows))
            head_b = F.pad(self.op_bias, (0, R - head_rows))
        scores = scores + F.linear(
            h_op,
            head_w.to(device=h_op.device, dtype=h_op.dtype),
            head_b.to(device=h_op.device, dtype=h_op.dtype),
        )

        queries = getattr(op_layer, '_menu_seats', None)
        ch = getattr(op_layer, 'chooser', None)
        if (
            prefix is not None
            and queries is not None
            and ch is not None
            and ch.prefix_projection.shape[1] > 0
            and prefix['is'].shape[-1] == ch.seat_match.shape[0]
        ):
            from TreeRead import read_scores

            scores = scores + read_scores(
                ch.seat_match,
                ch.flag_weight,
                ch.prefix_projection,
                ch.mlp[-1].weight,
                prefix,
                queries,
            ).to(device=scores.device, dtype=scores.dtype)
        return scores

    def step(
        self,
        cognitive_state,
        found,
        tree_key,
        *,
        place_state=None,
        stack=None,
        mtm_state=None,
        mtm_objects=None,
        prefix=None,
        loop_context=None,
        delimiter_context=None,
        separate: bool = False,
    ):
        """Run one unified Attention MLP step returning ``(h, menu_scores, request)``."""
        h = self.encode_round(
            cognitive_state, found, place_state, stack,
            mtm_state=mtm_state, mtm_objects=mtm_objects,
        )
        scores = self.dispatch_scores(
            h,
            tree_key,
            prefix=prefix,
            loop_context=loop_context,
            delimiter_context=delimiter_context,
            separate=separate,
        )
        request = self.sensory_request(h)
        return h, scores, request


def install(model):
    """Install ``model.attention_network`` when ``request_read`` and ``operation_layer`` exist."""
    model.attention_network = None
    rr = getattr(model, 'request_read', None)
    op_layer = model._stm_reducer() if hasattr(model, '_stm_reducer') else None
    if rr is None or op_layer is None:
        return None
    registry = getattr(model, 'where_registry', None)
    net = AttentionNetwork(
        rr,
        op_layer,
        registry,
        max_states=int(getattr(model, 'max_states', 4) or 4),
    )
    model.attention_network = net
    return net
