"""Attention: the network that chooses each round's operator.

Attention reads two structures and nothing else: the cognitive state
(:class:`CognitiveState.CognitiveState`: the current field ``symbols`` and
the delayed trace ``primed``, with the binding seats and proprioception's
rows that are part of it) and STM. It produces two things: one score for
each operator on the menu, and the values of its own percepts, which it
writes each round as rows of proprioception and reads the next.

```
h        = relu(first(cognition summaries, proprioceptive rows) + stm_proj(tree readout))
scores   = op_head · h + op_bias + read_scores(pending structure)
percepts = sigmoid(write · h + write_bias)
```

The summaries and the tree readout are the round's shared encoding
(:class:`LookNetwork.SharedEncoding`), which ``look`` and ``act`` read as
well, each through a first layer of its own. No hidden vector passes from
Attention to either: they read what it wrote on its percepts.
"""

from __future__ import annotations

import copy
import math
import weakref
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F


def progress_logits(weights, width, idle):
    scale = math.log(width)
    if idle:
        return torch.tanh(weights / .05) * (2 * scale)
    effective = weights * (1 + (weights / .002).square())
    return torch.asinh(effective / .05) * scale


def advance_progress(weights, delta, width, idle):
    """Transport a Bellman step in score units through the inverse read chart."""
    if width < 2:
        return weights
    logits = progress_logits(weights.float(), width, idle) + delta.float()
    normalized = logits / math.log(width)
    if idle:
        eps = torch.finfo(normalized.dtype).eps
        updated = .05 * torch.atanh((normalized / 2).clamp(-1 + eps, 1 - eps))
    else:
        # Solve u + u^3 = .05/.002 sinh(logit/log(width)), u = w/.002.
        root = math.sqrt(3)
        effective = (.05 / .002) * torch.sinh(normalized)
        updated = (.004 / root) * torch.sinh(torch.asinh(1.5 * root * effective) / 3)
    return torch.where(delta == 0, weights, updated.to(weights))


class AttentionRound(NamedTuple):
    """What Attention gives at one round."""
    #: One score for each operator on the menu ``[B, R]``.
    scores: torch.Tensor
    #: The values of its own percepts ``[B, AttentionNetwork.own]``.
    percepts: torch.Tensor
    #: The round's shared encoding (:class:`LookNetwork.Encoded`), as
    #: Attention read it: ``look`` and ``act`` read the same.
    encoded: tuple
    idle: torch.Tensor | None = None
    value: torch.Tensor | tuple[torch.Tensor, torch.Tensor] | None = None


class OperatorCritic(nn.Module):
    """Independent operator rows, including the final explicit idle command."""

    def __init__(self, names, inputs, hidden=8, *, normalized=None):
        super().__init__()
        from SigmaPiOperator import normalized_enabled
        self.normalized = normalized_enabled() if normalized is None else normalized
        self.names = tuple(names) + ('idle',)
        if len(set(self.names)) != len(self.names) or not 8 <= hidden <= 16:
            raise ValueError('expected distinct canonical operators and 8..16 products')
        self.inputs = inputs
        self.hidden = hidden
        n = len(self.names)
        powers = torch.empty(n, hidden, inputs).uniform_(-1., 1.)
        powers = F.normalize(powers, p=1, dim=-1) * .5
        # Cover all eight conjunctions of the three control coordinates.
        # A zero Sigma keeps each new action neutral with a live Pi basis.
        phase = torch.arange(hidden)[:, None] // torch.tensor([4, 2, 1])
        # Unequal powers break the linear symmetry of complementary pairs.
        powers[:, :, -3:] = ((phase % 2).float() * 2 - 1) * torch.empty(hidden, 3).uniform_(.5, 1.5)
        self.cost_pi = nn.Parameter(powers, requires_grad=False)
        self.cost_sigma = nn.Parameter(torch.zeros(n, 1, hidden), requires_grad=False)
        self.bias = nn.Parameter(torch.zeros(n, 2), requires_grad=False)
        self.register_buffer('coverage', torch.zeros(n))
        # Tensor-only checkpoints use a name table alongside the batched rows.
        self.register_buffer('operator_names', torch.tensor(list('\0'.join(self.names).encode()), dtype=torch.uint8))

    def align(self, state, prefix):
        key = prefix + 'operator_names'
        if key not in state:
            return
        old = bytes(state[key].detach().cpu().tolist()).decode().split('\0')
        if len(set(old)) != len(old):
            raise ValueError('ambiguous cost critic checkpoint')
        pi = state[prefix + 'cost_pi']
        from architecture import WHERE_WIRES
        if self.inputs == pi.size(-1) + WHERE_WIRES:
            state[prefix + 'cost_pi'] = torch.cat((pi[..., :-3],
                pi.new_zeros(*pi.shape[:-1], WHERE_WIRES), pi[..., -3:]), -1)
        if tuple(old) == self.names:
            return
        positions = {name: i for i, name in enumerate(old)}
        for name in ('cost_pi', 'cost_sigma', 'bias', 'coverage'):
            source = state[prefix + name]
            target = getattr(self, name).detach().to(source)
            if source.shape != (len(old), *target.shape[1:]):
                raise ValueError('incompatible cost critic shape: ' + name)
            state[prefix + name] = torch.stack(tuple(
                source[positions[op]] if op in positions else target[i]
                for i, op in enumerate(self.names)))
        state[key] = self.operator_names.detach().clone()

    def _load_from_state_dict(self, state, prefix, *args):
        self.align(state, prefix)
        super()._load_from_state_dict(state, prefix, *args)

    def columns(self):
        # The menu shares one destination budget per product column.
        # Weights are projected on publication, never at each pump.
        return self.cost_sigma, (1. - self.cost_sigma[:, 0].abs().sum(0)).clamp_min(0.)

    def read_columns(self, positive, negative):
        signed = self.cost_sigma[:, 0]
        return (positive * signed.relu() + negative * (-signed).relu()).sum(-1)

    @staticmethod
    def _partition(pos, neg):
        scale = ((pos + neg).sum(-1, keepdim=True) * (1. + 4 * torch.finfo(pos.dtype).eps)).clamp_min(1.)
        return pos / scale, neg / scale

    def forward(self, state):
        from SigmaPi4 import smooth_lanes
        from SigmaPiOperator import cost_pi_product
        with torch.autocast(state.device.type, enabled=False):
            logs = smooth_lanes(state.float()).clamp_min(1.e-12).log()
            pos, neg = cost_pi_product(logs, self.cost_pi, menu=True)
            if self.normalized:
                pos, neg = self._partition(pos, neg)
                return self.read_columns(pos, neg)
            net = pos - neg
            z = (net * self.cost_sigma[:, 0]).sum(-1) + self.bias[:, 0] - self.bias[:, 1]
            return z.tanh()

    def seen_inverses(self, action, active):
        """Compute per-operator log-chart inverses once across all active rows."""
        from SigmaPiOperator import cost_pi_inverse
        with torch.autocast(self.cost_pi.device.type, enabled=False):
            n_ops = len(self.names)
            rows = torch.arange(n_ops, device=action.device)
            seen = ((rows[:, None] == action) & active[None]).any(1)
            basis = torch.where(seen[:, None, None], self.cost_pi.float(), 0.)
            return torch.where(seen[:, None, None], cost_pi_inverse(basis), 0.)

    def corrections(self, state, action, target, active, *, op_inverse=None, input_role='fit'):
        """Fit weights to realized returns. Invert either a representation
        target (fit) or a lower cost target (control) for the input only.
        """
        if input_role not in ('fit', 'control'):
            raise ValueError('unknown critic input role')
        from SigmaPi4 import smooth_lanes
        from SigmaPiOperator import cost_pi_inverse, cost_pi_product
        with torch.autocast(state.device.type, enabled=False):
            x = torch.where(active[:, None], state.float(), 0.)
            logs = smooth_lanes(x).clamp_min(1.e-12).log()
            if op_inverse is None:
                # Fixed-size inverse cache. Padding aliases an executed row
                # rather than factoring unused operators. One entry per name.
                rows = torch.arange(len(self.names), device=x.device)
                route = (rows[:, None] == action) & active[None]
                seen = route.any(1)
                first = seen.long().argmax()
                at = torch.where(active, action, first)
                rank = seen.long().cumsum(0) - 1
                slots = rows[:min(len(rows), len(action))]
                assigned = (slots[:, None] == rank) & seen
                ids = torch.where(assigned.any(1), assigned.long().argmax(1), first)
                basis = self.cost_pi.index_select(0, ids)
                inverse = cost_pi_inverse(torch.where(assigned.any(1)[:, None, None], basis, 0.))
                slot = rank.index_select(0, at).clamp_min(0)
            else:
                at = torch.where(active, action, 0).clamp_min(0)
                inverse = op_inverse
                slot = at
            powers = self.cost_pi.index_select(0, at)
            sigma = self.cost_sigma[:, 0].index_select(0, at)
            bias = self.bias.index_select(0, at)
            pos, neg = cost_pi_product(logs, powers)
            if self.normalized:
                pos, neg = self._partition(pos, neg)
                # A zero column is free to take mass on its first encounter.
                features = torch.where(sigma < 0, -neg, pos)
                z = (sigma * features).sum(-1)
                desired = target.clamp(-1., 1.)  # deferred recall can earn a signed rebate
            else:
                features = pos - neg
                z = (features * sigma).sum(-1) + bias[:, 0] - bias[:, 1]
                wanted = target.clamp(-.95, .95)
                desired = .5 * ((1 + wanted).log() - (1 - wanted).log())
            error = torch.where(active, desired - z, 0.)
            step = error if self.normalized else error / features.square().sum(1).clamp_min(1.e-4)
            ds = features * step[:, None]
            db = torch.zeros_like(bias) if self.normalized else torch.stack((error, -error), -1) * .5
            norm = sigma.square().sum(1, keepdim=True)
            shift = torch.where(norm > 2.**-40, sigma * error[:, None] / norm.clamp_min(2.**-40), 0.)
            def move(old, delta):
                change = (old + delta).clamp(1.e-8, 1.).log() - old.clamp_min(1.e-8).log()
                return torch.where(active[:, None], change, 0.)
            dp, dn = move(pos, .5 * shift), move(neg, -.5 * shift)
            same = dp[:, :, None] * logs[:, :1] + dn[:, :, None] * logs[:, 1:]
            cross = dp[:, :, None] * logs[:, 1:] + dn[:, :, None] * logs[:, :1]
            dw = torch.where(powers >= 0, same, -cross) / logs.square().sum((1, 2), keepdim=True).clamp_min(1.e-6)
            if input_role == 'control':
                # Do not spend a negative rebate by trying to raise it to zero.
                lower = torch.where(active, -z.clamp_min(0.), 0.)
                shift = torch.where(norm > 2.**-40, sigma * lower[:, None] / norm.clamp_min(2.**-40), 0.)
                dp, dn = move(pos, .5 * shift), move(neg, -.5 * shift)
            # log(sigmoid(x)) - log(sigmoid(-x)) == x.
            dx = (inverse.index_select(0, slot) @ (dp - dn).unsqueeze(-1)).squeeze(-1)
            return dw, ds[:, None], db, dx


class AttentionNetwork(nn.Module):
    """The chooser of each round's operator, with layers of its own.

    ``first``, ``tail_proj``, ``proprio_proj`` and ``stm_proj`` are its first
    layer, ``op_head`` and ``op_bias`` score the menu, and ``write`` gives
    its own percepts, ``own`` of them: the width of that head, read from
    ``architecture.attentionPercepts`` when the network is built (or given
    as ``own``). The binding and STM projections start at zero.
    The shared hidden layer starts sensitive to the last stroke through
    proprioception. All operators start tied at the zero ``op_head``.
    ``write`` starts with its weights at zero and its
    bias at ``architecture.requestReadStart``, so the percepts are silent
    until trained.

    Holds non-owning ``weakref`` handles to the shared encoding and to the
    operation layer, whose menu it scores and whose read of the pending
    structure (:func:`TreeRead.read_scores`) it adds.
    """

    def __init__(self, encoding, operation_layer, width=None, own=None, sigma_pi=None):
        super().__init__()
        from util import TheXMLConfig
        self.__dict__['_encoding_ref'] = weakref.ref(encoding)
        self.__dict__['_operation_layer_ref'] = weakref.ref(operation_layer)
        self.__dict__['_prefix_cache'] = None
        #: Whether the first layer and the heads are Sigma/Pi stacks
        #: (``architecture.sigmaPiPredictors``).
        self.sigma_pi_critic = bool(TheXMLConfig.training('sigmaPiCostCritic', False))
        self.use_sigma_pi = self.sigma_pi_critic or bool(
            TheXMLConfig.get('architecture.sigmaPiPredictors', default=True) if sigma_pi is None else sigma_pi)
        # Evidence for forward and backward adjacency in the perceptual cut.
        self.register_buffer('scan_counts', torch.zeros(2))
        self.width = int(TheXMLConfig.get('architecture.attentionWidth') if width is None else width)
        menu_rows = getattr(operation_layer, '_menu_rows', None)
        menu_size = int(menu_rows.shape[0]) if torch.is_tensor(menu_rows) and menu_rows.numel() else 1
        from LookNetwork import sigma_pi_stack

        def silent(inputs):
            layer = nn.Linear(inputs, self.width, bias=False)
            nn.init.zeros_(layer.weight)
            return layer
        if self.use_sigma_pi:
            # One encoder over the whole encoding Attention reads.
            self.has_stm = bool(encoding.stm_width)
            total_in = encoding.fields_width + 8 + encoding.proprio_width + (encoding.stm_width or 0)
            self.encoder = sigma_pi_stack(total_in, self.width, self.width, live=True)
            self.stm_proj = None
        else:
            self.first = nn.Linear(encoding.fields_width, self.width)
            self.tail_proj = silent(8)
            self.proprio_proj = silent(encoding.proprio_width)
            self.stm_proj = silent(encoding.stm_width) if encoding.stm_width else None
        self.lagged_rounds = bool(TheXMLConfig.get('architecture.laggedRounds', default=False))
        self.synchronous_rounds = (not TheXMLConfig.get('architecture.pipelinedRounds', default=False)
                                   or TheXMLConfig.get('architecture.synchronousRounds', default=False))
        if self.synchronous_rounds and self.lagged_rounds:
            raise ValueError('synchronousRounds cannot use laggedRounds')
        staged = self.synchronous_rounds or TheXMLConfig.get('architecture.pipelinedRounds', default=False)
        if self.lagged_rounds and not staged:
            raise ValueError('laggedRounds requires pipelinedRounds')
        if self.sigma_pi_critic:
            if not TheXMLConfig.training('noBackprop', False):
                raise ValueError('sigmaPiCostCritic requires noBackprop')
            self.viterbi_credit = True
            self.encoder.requires_grad_(False)
        else:
            self._policy_heads(staged, menu_size)
        self._init_outputs(encoding, operation_layer, menu_size, own)

    def _policy_heads(self, staged, menu_size):
        from LookNetwork import sigma_pi_stack
        from util import TheXMLConfig
        if staged:
            self.idle_head = nn.Parameter(torch.zeros(3, self.width))
            self.idle_bias = nn.Parameter(torch.zeros(3))
            self.progress_idle = nn.Parameter(torch.zeros(4, 3))
        else:
            self.register_parameter('idle_head', None)
            self.register_parameter('idle_bias', None)
            self.register_parameter('progress_idle', None)
        self.viterbi_credit = bool(TheXMLConfig.get('architecture.viterbiCredit', default=True))
        if self.use_sigma_pi:
            # Scores and value read out in [-1, 1], scaled by a constant;
            # every learned weight is the stacks'.
            self.op_head = sigma_pi_stack(self.width, menu_size, min(self.width, max(32, min(menu_size, 64))))
            self.register_parameter('op_bias', None)
            # An absent head is a registered empty slot, so a copy keeps it.
            self.register_module('value_head', sigma_pi_stack(self.width, 1, min(self.width, 32))
                                 if self.viterbi_credit else None)
        else:
            self.op_head = nn.Parameter(torch.zeros(menu_size, self.width))
            self.op_bias = nn.Parameter(torch.zeros(menu_size))
        if self.use_sigma_pi:
            pass  # value_head is built with op_head
        elif self.viterbi_credit:
            self.value_head = nn.Linear(self.width, 1)
            nn.init.zeros_(self.value_head.weight)
            nn.init.zeros_(self.value_head.bias)
        else:
            self.register_module('value_head', None)
        # A direct, initially indifferent connection from unit_pending.
        self.pending_gain = nn.Parameter(torch.zeros(()))
        self.progress_menu = nn.Parameter(torch.zeros(3, menu_size))
        if TheXMLConfig.training('noBackprop', False):
            # Last row is the pipeline's explicit idle action.
            self.register_buffer('local_cost', torch.zeros(menu_size + 1, self.width + 1))
            self.register_buffer('action_coverage', torch.zeros(menu_size + 1))

    def _init_outputs(self, encoding, operation_layer, menu_size, own):
        from LookNetwork import sigma_pi_stack
        from util import TheXMLConfig
        if self.synchronous_rounds and own is None:
            own = TheXMLConfig.get('architecture.synchronousAttentionPercepts', default=64)
        own = int(TheXMLConfig.get('architecture.attentionPercepts') if own is None else own)
        if not 0 < own <= encoding.proprio_width:
            raise ValueError(f"Attention's own percepts take rows of proprioception: {own} of {encoding.proprio_width}")
        self.field_delay = 2 if TheXMLConfig.get('architecture.twoWayPump', default=False) else 1
        self.downward = None
        self.field_width = 0
        if encoding.concept_dim:
            # Two query directions per conceptual order. Project only onto
            # the packed codebook, so seat churn never resizes parameters.
            orders = len(encoding.order_caps)
            self.field_rank = min(encoding.concept_dim, 32 // orders)
            if not self.field_rank:
                raise ValueError('attentionDownward supports at most 32 conceptual orders')
            self.field_width = 2 * self.field_rank * orders
            self.downward = sigma_pi_stack(self.width, self.field_width, min(32, self.width))
        if self.sigma_pi_critic:
            names = operation_layer._rule_owner.rule_names
            if len(names) != menu_size:
                raise ValueError('Attention menu and cost critic disagree')
            from architecture import WHERE_WIRES
            self.region_width = WHERE_WIRES
            self.critic = OperatorCritic(names, self.width + own + self.region_width + self.field_width + 3,
                int(TheXMLConfig.training('sigmaPiCostHidden', 8)))
        # Either the proprioceptive writer or downward head needs the
        # neutral logit, including the legacy non-Sigma/Pi writer.
        self.register_buffer('write_start', torch.tensor(
            float(TheXMLConfig.get('architecture.requestReadStart'))), persistent=False)
        if self.use_sigma_pi:
            self._own = own
            self.write = (sigma_pi_stack(self.width, own, min(self.width, max(32, min(own, 64))))
                          if own > 0 else None)
            return
        self.write = nn.Linear(self.width, own)
        nn.init.zeros_(self.write.weight)
        nn.init.constant_(self.write.bias, float(TheXMLConfig.get('architecture.requestReadStart')))

    #: The range of a Sigma/Pi head's menu scores and percept logits, whose
    #: stacks read out in ``[-1, 1]``.
    SIGMA_PI_LOGIT_SCALE = 4.0
    #: The range of a Sigma/Pi value estimate: Bellman returns sum the
    #: costs of several rounds, beyond the stack's ``[-1, 1]``.
    SIGMA_PI_VALUE_SCALE = 4.0

    def pending_scores(self, scores, column, pending):
        """Learn whether to enqueue a buffered unit, in lexical menu units."""
        # Unity slope at the origin. Repeated updates give stronger
        # evidence without saturating the menu on the first Adam step.
        gain = torch.tanh(self.pending_gain * (1 + self.pending_gain.abs() / .001))
        boost = pending[:, None] * (gain * (2 * math.log(scores.shape[1])))
        return scores.index_add(1, column, boost.to(scores))

    def progress_scores(self, scores, unread, accepted, painted):
        """Read stage-specific preferences for every operator, initially tied."""
        progress = torch.stack((unread & ~painted, accepted & ~painted, painted), -1)
        width = scores.shape[1]
        weights = self.progress_menu[:, :width]
        bias = progress_logits(weights, width, False)
        return scores + F.pad(progress.to(scores) @ bias.to(scores), (0, width - bias.shape[1]))

    def progress_idle_scores(self, idle, width, unread_empty, unread_pending, ready, painted):
        """Stage-specific idle preferences across empty, pending, ready, and painted phases."""
        if self.progress_idle is None:
            return idle
        progress = torch.stack((unread_empty, unread_pending, ready, painted), -1)
        bias = progress_logits(self.progress_idle, width, True)
        return idle + progress.to(idle) @ bias.to(idle)

    @property
    def own(self):
        """How many percepts Attention writes: the last rows of
        proprioception's seats."""
        if self.use_sigma_pi:
            return self._own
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
        result.lagged_rounds = self.lagged_rounds
        result.synchronous_rounds = self.synchronous_rounds
        result.viterbi_credit = self.viterbi_credit
        result.use_sigma_pi = self.use_sigma_pi
        for name in ('_own', 'has_stm', 'sigma_pi_critic', 'field_width', 'field_rank', 'region_width'):
            if name in self.__dict__:
                result.__dict__[name] = self.__dict__[name]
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
        state_dict.setdefault(prefix + 'scan_counts', torch.zeros_like(self.scan_counts))
        if self.sigma_pi_critic:
            # The child aligns its own named rows before copying parameters.
            return super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                                  missing_keys, unexpected_keys, error_msgs)
        if not hasattr(self, 'local_cost'):
            for name in ('local_cost', 'action_coverage'):
                state_dict.pop(prefix + name, None)
        # A menu of another size: the rows it does not give start as built.
        current = self.state_dict()
        # Blink is appended to the named menu. Restore the entire learned
        # prefix when opening a pre-surface model with that extra control.
        # A Sigma/Pi head's menu rows are its last stage's output rows.
        owner = getattr(self.operation_layer, '_rule_owner', None)
        if getattr(owner, 'sensory_field_enabled', False):
            if self.use_sigma_pi:
                menu = ((f'op_head.stages.{len(self.op_head.stages) - 1}.sigma.weight', 0), ('progress_menu', 1))
            else:
                menu = (('op_head', 0), ('op_bias', 0), ('progress_menu', 1))
            for name, axis in menu:
                saved = state_dict.get(prefix + name)
                target = current[name]
                if saved is not None and saved.shape == target.narrow(axis, 0, target.size(axis) - 1).shape:
                    extra = target.narrow(axis, target.size(axis) - 1, 1)
                    state_dict[prefix + name] = torch.cat((saved, extra.detach().to(saved)), axis)
        if self.use_sigma_pi:
            # Dense heads of an earlier checkpoint are not read by the stacks.
            from LookNetwork import drop_retired_keys
            drop_retired_keys(self, state_dict, prefix)
        if self.idle_head is None:
            for key in ('idle_head', 'idle_bias', 'progress_idle'):
                state_dict.pop(prefix + key, None)
        if self.value_head is None:
            for key in ('value_head.weight', 'value_head.bias'):
                state_dict.pop(prefix + key, None)
        # Older checkpoints also scored the menu from private sensory inputs.
        for retired in ('stroke_feedback', 'canvas_feedback', 'painted_op_head',
                        'field_feedback', 'opening_feedback'):
            state_dict.pop(prefix + retired, None)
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
        if self.use_sigma_pi:
            from LookNetwork import sigma_pi_read
            w = self.encoder.stages[0].pi.raw
            parts = [encoded.fields, encoded.tail.detach(), encoded.proprio]
            if self.has_stm:
                parts.append(encoded.stm)
            cat = torch.cat([part.to(device=w.device, dtype=w.dtype) for part in parts], -1)
            return F.relu(sigma_pi_read(self.encoder, cat))
        like = dict(device=self.first.weight.device, dtype=self.first.weight.dtype)
        hidden = self.first(encoded.fields.to(**like))
        hidden = hidden + self.tail_proj(encoded.tail.detach().to(**like))
        hidden = hidden + self.proprio_proj(encoded.proprio.to(**like))
        if self.stm_proj is not None:
            hidden = hidden + self.stm_proj(encoded.stm.to(**like))
        return F.relu(hidden)

    @torch.no_grad()
    def observe_adjacency(self, spans, live):
        """Learn the direction of contiguous sensory transitions, without action labels."""
        start, end = spans.unbind(-1)
        pairs = live[:, 1:] & live[:, :-1]
        counts = torch.stack(((pairs & (end[:, :-1] == start[:, 1:])).sum(),
                              (pairs & (start[:, :-1] == end[:, 1:])).sum()))
        from BreakPacket import current
        packet = current()
        def publish():
            self.scan_counts.add_(counts.to(self.scan_counts))
        if packet is not None and packet.device is not None:
            packet.on_success(publish)
        else:
            publish()

    def scan_drive(self):
        forward, backward = self.scan_counts.float().log1p().unbind()
        return forward - backward

    def _project(self, x):
        """Fixed disjoint unit-norm directions shared by sensing and issuing."""
        d = x.size(-1)
        k = self.field_rank
        # Interleave coordinates so each port samples the whole code.
        groups = (d + k - 1) // k
        sums = F.pad(x, (0, groups*k - d)).unflatten(-1, (groups, k)).sum(-2)
        if d % k:
            sizes = groups - (torch.arange(k, device=x.device) >= d % k).to(x.dtype)
            return sums * sizes.rsqrt()
        return sums * (groups ** -0.5)

    def _directions(self, like):
        enc = self.encoding
        geo = enc._geometry
        if geo is None:
            raise RuntimeError('attentionDownward needs the admitted geometry')
        weights, inv = enc._codebook_weights_and_inv_norm(like.device, torch.float32)
        # The encoder invalidates the bank on publication or placement edits.
        cached = enc._field_cache.get('downward')
        if cached is not None and cached[0] is weights and cached[1] is geo:
            return cached[2]
        unit = weights.detach().float() * inv.detach()[:, None] * geo.live[:, None]
        directions = self._project(unit).split(geo.order_widths)
        enc._field_cache['downward'] = weights, geo, directions
        return directions

    def field_read(self, fields, directions=None):
        """Current paired centroids from the exact pump_fields packing."""
        enc = self.encoding
        geo = enc._geometry
        if geo is None or (4 * enc.rows > enc.fields_width and 5 * len(geo.rows) > enc.fields_width):
            width = 2 * len(enc.order_caps) * enc.concept_dim
            return self._project(fields[:, :width].reshape(len(fields), -1, enc.concept_dim).float()).flatten(1)
        if directions is None:
            directions = self._directions(fields)
        if 4 * enc.rows <= enc.fields_width:
            physical = fields[:, :2*enc.rows].reshape(len(fields), enc.rows, 2)
            current = physical.index_select(1, geo.rows)
        else:
            current = fields[:, :5*len(geo.rows)].reshape(len(fields), -1, 5)[..., :2]
        with torch.autocast(fields.device.type, enabled=False):
            return torch.cat([(x.float().transpose(1, 2) @ w).flatten(1)
                              for x, w in zip(current.split(geo.order_widths, 1),
                                              directions, strict=True)], 1)

    def downward_read(self, h, fields, directions):
        return self.field_read(fields, directions), self.emphasis(h, directions)

    def emphasis(self, h, directions=None):
        if directions is None:
            directions = self._directions(h)
        from LookNetwork import sigma_pi_read
        with torch.autocast(h.device.type, enabled=False):
            query = sigma_pi_read(self.downward, h.float()).float().reshape(
                len(h), len(self.encoding.order_caps), 2, -1)
            logits = torch.cat([q @ w.T for q, w in zip(query.unbind(1), directions,
                                                          strict=True)], -1).transpose(1, 2)
            start = self.write_start.float()
            strength = (torch.sigmoid(start + logits * self.SIGMA_PI_LOGIT_SCALE)
                        - torch.sigmoid(start)).relu()
            return strength / strength.sum((1, 2), keepdim=True).clamp_min(1.)

    def percepts(self, h):
        """Attention's own percepts ``[B, own]`` for this round. The write
        is not detached."""
        if self.use_sigma_pi:
            if self.write is None:
                return h.new_zeros(h.shape[0], 0)
            from LookNetwork import sigma_pi_read
            logits = sigma_pi_read(self.write, h).to(h.dtype) * self.SIGMA_PI_LOGIT_SCALE
            return torch.sigmoid(logits + self.write_start.to(h))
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
        fields = (0, STMChunks.CHILDREN, STMChunks.OPERATOR, STMChunks.ROOTS, STMChunks.DEPTH)
        if (any(stm[field].is_inference() for field in fields)
                or (torch.is_tensor(arguments) and arguments.is_inference())):
            return node_rows(language, stm)
        def identity(t):
            # The loop repacks views. Track their underlying storage and
            # logical extent, retaining the tree below to prevent id reuse.
            if self.sigma_pi_critic and t._base is not None:
                return (id(t._base), t.storage_offset(), t.size(), t.stride(), t.dtype, t._version)
            return id(t), t._version

        key = (id(language), *(identity(stm[field]) for field in fields),
               id(arguments), None if arguments is None else getattr(arguments, '_version', None))
        cached = self.__dict__.get('_prefix_cache')
        if cached is not None and cached[0] == key:
            return cached[3]
        kernel = getattr(self, '_compiled_nodes', None)
        if kernel is None:
            rows = node_rows(language, stm)
        else:
            from TreeRead import seat_tables
            like = stm[STMChunks.BUFFER]
            rows = kernel(language, stm, seat_tables(language, device=like.device, dtype=like.dtype))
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
        if self.use_sigma_pi:
            from LookNetwork import sigma_pi_read
            scores = sigma_pi_read(self.op_head, h).to(h.dtype) * self.SIGMA_PI_LOGIT_SCALE
            head_rows = scores.shape[1]
            scores = scores[:, :R] if R <= head_rows else F.pad(scores, (0, R - head_rows))
            return self._read_pending(scores, stm)
        head_rows = self.op_head.shape[0]
        if R == head_rows:
            head_w, head_b = self.op_head, self.op_bias
        elif R < head_rows:
            head_w, head_b = self.op_head[:R], self.op_bias[:R]
        else:
            head_w = F.pad(self.op_head, (0, 0, 0, R - head_rows))
            head_b = F.pad(self.op_bias, (0, R - head_rows))
        scores = F.linear(h, head_w.to(h), head_b.to(h))
        return self._read_pending(scores, stm)

    def _read_pending(self, scores, stm):
        """``scores`` with each operator's read of the pending structure of
        ``stm`` added."""
        op_layer = self.operation_layer
        if stm is None:  # pump already supplied the ordered roots in the encoding
            return scores
        prefix = self._pending(stm)
        chooser = op_layer.chooser
        if prefix is not None and prefix['is'].shape[-1] == chooser.seat_match.shape[0]:
            scores = scores + chooser.score_prefix(prefix, op_layer._menu_seats).to(
                device=scores.device, dtype=scores.dtype)
        return scores

    def forward(self, cognitive_state, stm=None):
        """Read the live graph on cognition. Standalone callers may
        supply an unseated tree when the state has none."""
        if cognitive_state.tree is not None:
            return self.decide(self.encoding(cognitive_state), cognitive_state.tree.graph)
        return self.decide(self.encoding(cognitive_state, stm), stm)

    def predict_value(self, h):
        """Scalar state-outlook estimate ``[B]`` for Bellman/Viterbi credit, or ``None``."""
        if self.sigma_pi_critic or self.value_head is None:
            return None
        if self.use_sigma_pi:
            from LookNetwork import sigma_pi_read
            return (sigma_pi_read(self.value_head, h).to(h.dtype) * self.SIGMA_PI_VALUE_SCALE).squeeze(-1)
        return F.linear(h, self.value_head.weight.to(h), self.value_head.bias.to(h)).squeeze(-1)

    def decide(self, encoded, stm, phase=None, region=None, hidden=None, contact=None):
        """Score a shared committed encoding without running the encoder twice."""
        units = None if torch.compiler.is_compiling() else getattr(self, '_compiled_units', None)
        h = hidden if hidden is not None else (self.units(encoded) if units is None else units(self, encoded))
        if self.sigma_pi_critic:
            if phase is None:
                phase = h.new_zeros(len(h), 3)
            # Retain a direct read of the previous write for local credit.
            prior = encoded.proprio[:, -self.own:]
            if region is None:
                region = h.new_zeros(len(h), self.region_width)
            if self.downward is not None and contact is None:
                contact = self.field_read(encoded.fields)
            contact = () if contact is None else (contact,)
            state = torch.cat((h, prior, region.to(h), *contact, phase.to(h)), 1).detach().float()
            cost = None if torch.compiler.is_compiling() else getattr(self.critic, '_compiled_cost', None)
            q = self.critic(state) if cost is None else cost(self.critic, state)
            logits = -self.SIGMA_PI_LOGIT_SCALE * q
            scores = self._read_pending(logits[:, :-1], stm)
            return AttentionRound(scores, self.percepts(h), encoded,
                                  logits[:, -1:].expand(-1, 3), (state, q))
        idle = None if self.idle_head is None else F.linear(h, self.idle_head, self.idle_bias)
        scores = self.scores(h, stm)
        if hasattr(self, 'local_cost'):
            features = F.pad(h.float(), (0, 1), value=1.)
            cost = features @ self.local_cost.T
            scores = scores - cost[:, :scores.size(1)]
            if idle is not None:
                idle = idle - cost[:, -1:] * idle.new_tensor([0., 1., 0.])
            raw = [encoded.fields, encoded.tail, encoded.proprio]
            if self.has_stm:
                raw.append(encoded.stm)
            return AttentionRound(scores, self.percepts(h), encoded, idle, torch.cat([features, *raw], 1))
        return AttentionRound(scores, self.percepts(h), encoded, idle, self.predict_value(h))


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
    tree = getattr(op_layer, '_tree_menu_columns', None)
    if not getattr(net, 'use_sigma_pi', False) and net.width >= 8 and tree is not None and tree.numel():
        from Proprioception import operator_slots, rows
        _, operators = operator_slots(model, op_layer)
        # Blink feedback follows the previous record, preserving its offsets.
        layout = rows(operators - int(getattr(model, 'sensory_field_enabled', False)))
        # Start the one ReLU layer with both polarities of each feedback
        # signal. A zero projection together with a zero menu head would
        # give the same first update whether a unit was pending or not,
        # before a stroke and after one. No operator is preferred here.
        with torch.no_grad():
            group = torch.arange(net.width, device=device)
            words, pending, stroke = ((group // period % 2 * 2 - 1).to(net.first.bias)
                                      for period in (1, 2, 4))
            projection = net.proprio_proj.weight
            projection[:, layout['words_left']] = 4 * words
            projection[:, layout['unit_pending']] = 4 * pending
            projection[:, layout['stroke']] = stroke[:, None]
            net.first.bias.copy_(-2 * (words + pending + stroke + 2))
    model.attention_network = net
    if net.sigma_pi_critic and getattr(model, 'ltm', None) is not None:
        # Install columns before checkpoint import, even for evaluation.
        from IdentityCredit import configure
        configure(model.ltm, net.critic, getattr(model, '_inverse_session', None))
    return net
