"""Attention: the network that chooses each round's operator.

Attention reads two structures and nothing else: the cognitive state
(:class:`CognitiveState.CognitiveState`: the current field ``symbols`` and
the delayed trace ``primed``, with the binding seats and proprioception's
rows that are part of it) and STM. It produces two things: one score for
each operator on the menu, and the values of its own percepts, which it
writes each round as rows of proprioception and reads the next.

```
h        = relu(first(cognition summaries, proprioceptive rows) + stm_proj(STM embedding))
scores   = op_head · h + op_bias + read_scores(pending structure)
           + stroke_feedback · last_stroke + canvas_feedback · canvas_status
percepts = sigmoid(write · h + write_bias)
```

The summaries and the STM embedding are the round's shared encoding
(:class:`LookNetwork.SharedEncoding`), which ``look`` and ``act`` read as
well, each through a first layer of its own. No hidden vector passes from
Attention to either: they read what it wrote on its percepts.
"""

from __future__ import annotations

import copy
import weakref
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F


class AttentionRound(NamedTuple):
    """What Attention gives at one round."""
    #: One score for each operator on the menu ``[B, R]``.
    scores: torch.Tensor
    #: The values of its own percepts ``[B, AttentionNetwork.own]``.
    percepts: torch.Tensor
    #: The round's shared encoding (:class:`LookNetwork.Encoded`), as
    #: Attention read it: ``look`` and ``act`` read the same.
    encoded: tuple


class AttentionNetwork(nn.Module):
    """The chooser of each round's operator, with layers of its own.

    ``first``, ``tail_proj``, ``proprio_proj`` and ``stm_proj`` are its first
    layer, ``op_head`` and ``op_bias`` score the menu, and ``write`` gives
    its own percepts, ``own`` of them: the width of that head, read from
    ``architecture.attentionPercepts`` when the network is built (or given
    as ``own``). The projections of the binding seats, of
    proprioception's rows and of the STM embedding start at zero, and so
    does ``op_head``; ``write`` starts with its weights at zero and its
    bias at ``architecture.requestReadStart``, so the percepts are silent
    until trained.

    Holds non-owning ``weakref`` handles to the shared encoding and to the
    operation layer, whose menu it scores and whose read of the pending
    structure (:func:`TreeRead.read_scores`) it adds.
    """

    def __init__(self, encoding, operation_layer, width=None, own=None):
        super().__init__()
        from util import TheXMLConfig
        self.__dict__['_encoding_ref'] = weakref.ref(encoding)
        self.__dict__['_operation_layer_ref'] = weakref.ref(operation_layer)
        self.__dict__['_prefix_cache'] = None
        self.width = int(TheXMLConfig.get('architecture.attentionWidth') if width is None else width)
        menu_rows = getattr(operation_layer, '_menu_rows', None)
        menu_size = int(menu_rows.shape[0]) if torch.is_tensor(menu_rows) and menu_rows.numel() else 1

        def silent(inputs):
            layer = nn.Linear(inputs, self.width, bias=False)
            nn.init.zeros_(layer.weight)
            return layer
        self.first = nn.Linear(encoding.fields_width, self.width)
        self.tail_proj = silent(8)
        self.proprio_proj = silent(encoding.proprio_width)
        self.stm_proj = silent(encoding.stm_width) if encoding.stm_width else None
        self.op_head = nn.Parameter(torch.zeros(menu_size, self.width))
        self.op_bias = nn.Parameter(torch.zeros(menu_size))
        # Direct feedback from the last stroke to every action. Both the
        # hidden proprioception projection and the menu head start silent,
        # so their product cannot learn a transition on the first update.
        from architecture import WHERE_WIRES
        self.stroke_feedback = nn.Parameter(torch.zeros(menu_size, WHERE_WIRES))
        # Distinct score offsets before the first stroke and afterwards let
        # an action learn to start and stop independently of its location.
        self.canvas_feedback = nn.Parameter(torch.zeros(menu_size, 3))
        # What should happen next depends jointly on the context and on
        # whether the previous action has already produced a stroke.
        self.painted_op_head = nn.Parameter(torch.zeros_like(self.op_head))
        # Read the observed semantic field directly as well as through the
        # hidden units. A cue distinguishing speech from silence can then
        # receive credit from the first decision at which it is perceived.
        self.field_feedback = nn.Parameter(torch.zeros(2, menu_size, encoding.fields_width))
        self.opening_feedback = nn.Parameter(torch.zeros(menu_size, encoding.fields_width))
        own = int(TheXMLConfig.get('architecture.attentionPercepts') if own is None else own)
        if not 0 < own <= encoding.proprio_width:
            raise ValueError(f"Attention's own percepts take rows of proprioception: {own} of {encoding.proprio_width}")
        self.write = nn.Linear(self.width, own)
        nn.init.zeros_(self.write.weight)
        nn.init.constant_(self.write.bias, float(TheXMLConfig.get('architecture.requestReadStart')))

    @property
    def own(self):
        """How many percepts Attention writes: the last rows of
        proprioception's seats."""
        return self.write.out_features

    @property
    def encoding(self):
        ref = self.__dict__.get('_encoding_ref')
        return None if ref is None else ref()

    @property
    def operation_layer(self):
        ref = self.__dict__.get('_operation_layer_ref')
        return None if ref is None else ref()

    def __deepcopy__(self, memo):
        cls = self.__class__
        result = cls.__new__(cls)
        memo[id(self)] = result
        nn.Module.__init__(result)
        result.width = self.width
        result.__dict__['_prefix_cache'] = None
        for p_name, p in self._parameters.items():
            result._parameters[p_name] = copy.deepcopy(p, memo)
        for m_name, m in self._modules.items():
            result._modules[m_name] = copy.deepcopy(m, memo)
        for b_name, b in self._buffers.items():
            result._buffers[b_name] = copy.deepcopy(b, memo)
        for ref_name in ('_encoding_ref', '_operation_layer_ref'):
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
        # A menu of another size: the rows it does not give start as built.
        current = self.state_dict()
        if prefix + 'painted_op_head' not in state_dict and prefix + 'op_head' in state_dict:
            state_dict[prefix + 'painted_op_head'] = state_dict[prefix + 'op_head'].clone()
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

    def units(self, encoded):
        """Attention's hidden state ``h`` ``[B, width]`` from the round's
        shared encoding."""
        like = dict(device=self.first.weight.device, dtype=self.first.weight.dtype)
        hidden = self.first(encoded.fields.to(**like))
        hidden = hidden + self.tail_proj(encoded.tail.detach().to(**like))
        hidden = hidden + self.proprio_proj(encoded.proprio.to(**like))
        if self.stm_proj is not None:
            hidden = hidden + self.stm_proj(encoded.stm.to(**like))
        return F.relu(hidden)

    def percepts(self, h):
        """Attention's own percepts ``[B, own]`` for this round. The write
        is not detached."""
        return torch.sigmoid(self.write(h))

    def _pending(self, stm):
        """Each operator's own read of the pending structure: the tree's
        rows in prefix order (:func:`TreeRead.node_rows`), or ``None`` where
        there is no tree or the menu has no seats."""
        op_layer = self.operation_layer
        language = getattr(op_layer, '_rule_owner', None)
        chooser = getattr(op_layer, 'chooser', None)
        if (stm is None or language is None or chooser is None
                or getattr(op_layer, '_menu_seats', None) is None
                or chooser.prefix_projection.shape[1] == 0):
            return None
        from Memory import STMChunks
        from TreeRead import node_rows
        if torch.compiler.is_compiling():
            return node_rows(language, stm)
        arguments = getattr(getattr(language, 'parts_of_speech', None), '_value_arguments', None)
        fields = (0, STMChunks.CHILDREN, STMChunks.OPERATOR, STMChunks.STACK, STMChunks.DEPTH)
        if (any(stm[field].is_inference() for field in fields)
                or (torch.is_tensor(arguments) and arguments.is_inference())):
            return node_rows(language, stm)
        key = (id(language), *((id(stm[field]), stm[field]._version) for field in fields),
               id(arguments), None if arguments is None else getattr(arguments, '_version', None))
        cached = self.__dict__.get('_prefix_cache')
        if cached is not None and cached[0] == key:
            return cached[3]
        rows = node_rows(language, stm)
        # The tree is held with its rows, so that no other tensor takes its place.
        self.__dict__['_prefix_cache'] = (key, stm, arguments, rows)
        return rows

    def scores(self, h, stm=None):
        """``[B, R]``: every operator of the menu scored from ``h``, with
        each operator's read of the pending structure of ``stm``."""
        op_layer = self.operation_layer
        R = int(op_layer._menu_rows.shape[0])
        if R == 0:
            return h.new_zeros((h.shape[0], 0))
        head_rows = self.op_head.shape[0]
        if R == head_rows:
            head_w, head_b = self.op_head, self.op_bias
        elif R < head_rows:
            head_w, head_b = self.op_head[:R], self.op_bias[:R]
        else:
            head_w = F.pad(self.op_head, (0, 0, 0, R - head_rows))
            head_b = F.pad(self.op_bias, (0, R - head_rows))
        scores = F.linear(h, head_w.to(h), head_b.to(h))
        prefix = self._pending(stm)
        chooser = op_layer.chooser
        if prefix is not None and prefix['is'].shape[-1] == chooser.seat_match.shape[0]:
            from TreeRead import read_scores
            scores = scores + read_scores(
                chooser.seat_match,
                chooser.flag_weight,
                chooser.prefix_projection,
                chooser.mlp[-1].weight,
                prefix,
                op_layer._menu_seats,
            ).to(device=scores.device, dtype=scores.dtype)
        return scores

    def opening_context(self, observed, whole, memory):
        """Keep the opening's first observation in relation to its whole.

        This timing cue is intrinsic to an opening. It does not move when
        later training examples or other streams change their modality.
        """
        first = self.encoding.given(observed, memory).float()
        combined = self.encoding.given(whole, memory).float()
        delta = first - combined
        return F.layer_norm(delta, (delta.shape[-1],))

    def with_context(self, scores, opening, occupied):
        """Keep the observed cue available while looks change the present focus."""
        # The opening is the condition for starting a response. Once a
        # stroke exists, the running cognitive state and painted feedback
        # already score how to continue or stop it.
        width = min(scores.shape[1], self.opening_feedback.shape[0])
        context = F.linear(opening, self.opening_feedback[:width].to(opening)) * (~occupied[:, None])
        return scores + F.pad(context.to(scores), (0, scores.shape[1] - width))

    def with_stroke(self, scores, stroke, fill=None, encoded=None):
        """The menu conditioned on the location and occupancy of the motor canvas."""
        weight = self.stroke_feedback[:scores.shape[1]]
        feedback = F.linear(stroke.to(weight), weight)
        if fill is not None:
            occupied = fill > 0
            status = torch.stack((~occupied, occupied, fill), -1).to(weight)
            feedback = feedback + F.linear(status, self.canvas_feedback[:scores.shape[1]])
            if encoded is not None:
                field = F.layer_norm(encoded.fields, (encoded.fields.shape[-1],))
                empty, painted = self.field_feedback[:, :weight.shape[0]].unbind(0)
                present = torch.where(occupied[:, None],
                                      F.linear(field, painted.to(field)), F.linear(field, empty.to(field)))
                feedback = feedback + present.to(feedback)
                h = self.units(encoded)
                # Replace only the learned context scores on a painted
                # canvas. The common bias and the grammar's tree read apply
                # to both menus. A teacher rewarding the first stroke can
                # then change these empty-canvas weights independently.
                delta = self.painted_op_head[:weight.shape[0]] - self.op_head[:weight.shape[0]]
                feedback = feedback + occupied[:, None] * F.linear(h, delta.to(h))
        return scores + F.pad(feedback.to(scores), (0, scores.shape[1] - weight.shape[0]))

    def forward(self, cognitive_state, stm):
        """One round of Attention, from the cognitive state and the STM
        state ``stm`` (:class:`Memory.STMChunks`; ``None`` where the path
        keeps no tree): the scores of the menu, its own percepts, and the
        shared encoding it read (:class:`AttentionRound`)."""
        encoded = self.encoding(cognitive_state, stm)
        h = self.units(encoded)
        return AttentionRound(self.scores(h, stm), self.percepts(h), encoded)


def install(model):
    """Install ``model.attention_network`` when the shared encoding and the operation layer exist."""
    model.attention_network = None
    encoding = getattr(model, 'shared_encoding', None)
    op_layer = model._stm_reducer() if hasattr(model, '_stm_reducer') else None
    if encoding is None or op_layer is None:
        return None
    # Attention's start is drawn from its own fork, so that installing it
    # moves no other draw of the model.
    device = model._concept_owner().similarity_codebook.W.device
    with torch.random.fork_rng(devices=[]):
        net = AttentionNetwork(encoding, op_layer).to(device)
    model.attention_network = net
    return net
