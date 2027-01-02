"""Attention: the network that chooses each round's operator.

Compact attention reads the graph and prefix forest and returns heads,
orders and an operator bank. The pump projects the returned heads.

On the paired path, Attention reads two structures and nothing else: the cognitive state
(:class:`CognitiveState.CognitiveState`: the current field ``symbols`` and
the delayed trace ``primed``, with the binding seats and proprioception's
rows that are part of it) and STM. It produces one score for each operator
on the menu, and what it emphasizes of the concepts (:meth:`emphasis`).
Attention keeps no state of its own from round to round: what it lit stands
as activation on the graph's nodes, with the place of each node beside it.

```
h        = relu(first(cognition summaries, proprioceptive rows) + stm_proj(tree readout))
scores   = op_head · h + op_bias + read_scores(pending structure)
```

The summaries and the tree readout are the round's shared encoding
(:class:`LookNetwork.SharedEncoding`), which ``look`` and ``act`` read as
well, each through a first layer of its own. No hidden vector passes from
Attention to either: they read the graph it lit.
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
    #: The round's shared encoding (:class:`LookNetwork.Encoded`), as
    #: Attention read it: ``look`` and ``act`` read the same.
    encoded: tuple | torch.Tensor
    idle: torch.Tensor | None = None
    value: torch.Tensor | tuple[torch.Tensor, torch.Tensor] | None = None


def saved_percepts(state, prefix='attention.network.'):
    """How many percepts of its own Attention wrote in a saved model: the
    rows of its last write layer, none in a present one."""
    heads = [key for key in state if key.startswith(prefix + 'write.') and key.endswith('weight')
             and torch.is_tensor(state[key]) and state[key].ndim == 2 and '.pi.' not in key]
    return int(state[max(heads)].shape[0]) if heads else 0


class OperatorCritic(nn.Module):
    """Independent operator rows, including the final explicit idle command."""

    def __init__(self, names, inputs, hidden=8, *, normalized=None, forest=False, phase_width=3):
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
        self.phase_width = phase_width
        phase = torch.arange(hidden)[:, None] // torch.tensor([4, 2, 1])
        # Unequal powers break the linear symmetry of complementary pairs.
        if phase_width:
            powers[:, :, -3:] = ((phase % 2).float() * 2 - 1) * torch.empty(hidden, 3).uniform_(.5, 1.5)
        # One equal share of the destination budget per operator, rounded
        # down to a power of two. A never-sampled operator must not quote a
        # zero price while every successful move has a positive cost.
        self.forest = forest and self.normalized
        self.shares = 1 << (n - 1).bit_length() if self.forest else 1
        if self.forest and phase_width:
            powers[:, :, -3:] = powers[:, :, -3:].sign()
        self.cost_pi = nn.Parameter(powers, requires_grad=False)
        self.cost_sigma = nn.Parameter(torch.zeros(n, 1, hidden), requires_grad=False)
        if self.forest:
            self.cost_sigma.fill_(1. / self.shares)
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
        if self.inputs != pi.size(-1):
            raise ValueError('incompatible cost critic input layout')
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
        return (positive * signed.relu() - negative * (-signed).relu()).sum(-1)

    @staticmethod
    def _partition(pos, neg):
        scale = ((pos + neg).sum(-1, keepdim=True) * (1. + 4 * torch.finfo(pos.dtype).eps)).clamp_min(1.)
        return pos / scale, neg / scale

    def memberships(self, state):
        from SigmaPi4 import smooth_lanes
        if self.forest and self.phase_width:
            # Boolean phases use both poles of the sigmoid rather than
            # encoding false as an undecided literal with membership 1/2.
            state = torch.cat((state[..., :-3], 8 * state[..., -3:].float() - 4), -1)
        elif self.forest:
            from AttentionRF import Cortex
            at = Cortex.frontier
            state = torch.cat((state[..., :at.start], 8 * state[..., at] - 4, state[..., at.stop:]), -1)
        return smooth_lanes(state.float()).clamp_min(1.e-12).log()

    def forward(self, state):
        return self.evaluate(state)[0]

    def evaluate(self, state):
        """Return the menu and its local learning witnesses in the same contraction."""
        from SigmaPiOperator import cost_pi_product
        with torch.autocast(state.device.type, enabled=False):
            logs = self.memberships(state)
            pos, neg = cost_pi_product(logs, self.cost_pi, menu=True)
            if self.normalized:
                pos, neg = self._partition(pos, neg)
                q = self.read_columns(pos, neg)
                return q, logs, pos, neg, q
            net = pos - neg
            z = (net * self.cost_sigma[:, 0]).sum(-1) + self.bias[:, 0] - self.bias[:, 1]
            return z.tanh(), logs, pos, neg, z

    def seen_inverses(self, action, active):
        """Compute per-operator log-chart inverses once across all active rows."""
        from SigmaPiOperator import cost_pi_inverse
        with torch.autocast(self.cost_pi.device.type, enabled=False):
            n_ops = len(self.names)
            rows = torch.arange(n_ops, device=action.device)
            seen = ((rows[:, None] == action) & active[None]).any(1)
            basis = torch.where(seen[:, None, None], self.cost_pi.float(), 0.)
            return torch.where(seen[:, None, None], cost_pi_inverse(basis), 0.)

    def corrections(self, state, action, target, active, *, op_inverse=None, input_role='fit', receipt=None, with_direction=False, submit=None, lanes=None):
        """Fit weights to realized returns. Invert either a representation
        target (fit) or a lower cost target (control) for the input only.
        """
        if input_role not in ('fit', 'control'):
            raise ValueError('unknown critic input role')
        from SigmaPiOperator import cost_pi_inverse, cost_pi_product
        with torch.autocast(state.device.type, enabled=False):
            x = state if receipt is not None else torch.where(active[:, None], state.float(), 0.)
            logs = receipt[0] if receipt is not None else None
            sparse = isinstance(self, SparseCritic)
            if sparse and receipt is None:
                receipt = self.selected(x, action.clamp_min(0))
                logs = receipt[0]
            if logs is None:
                logs = self.memberships(x)
            if sparse and op_inverse is None:
                # Direct identity teaching needs no correction to the input.
                op_inverse = (self.cost_pi.new_zeros(len(self.names), 0, self.hidden)
                              if input_role == 'fit' else self.seen_inverses(action, active))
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
            sigma = self.columns()[0][:, 0].index_select(0, at)
            bias = self.bias.index_select(0, at)
            if receipt is None:
                pos, neg = cost_pi_product(logs, powers)
            else:
                _, pos, neg, z = receipt
            if self.normalized:
                if receipt is None:
                    pos, neg = self._partition(pos, neg)
                # A zero column is free to take mass on its first encounter.
                features = torch.where(sigma < 0, neg, pos)
                if receipt is None:
                    z = (sigma * features).sum(-1)
                desired = target.clamp(-1., 1.) / self.shares  # deferred recall can earn a signed rebate
            else:
                features = pos - neg
                if receipt is None:
                    z = (features * sigma).sum(-1) + bias[:, 0] - bias[:, 1]
                wanted = target.clamp(-.95, .95)
                desired = .5 * ((1 + wanted).log() - (1 - wanted).log())
            error = torch.where(active, desired - z, 0.)
            step = error if self.normalized else error / features.square().sum(1).clamp_min(1.e-4)
            if self.forest:
                # NLMS in per-operator shares. The outer learner still
                # controls publication and applies its learning rate once.
                step = error * (4 * self.shares) / features.square().sum(1).clamp_min(1.e-4)
            ds = features * step[:, None]
            db = torch.zeros_like(bias) if self.normalized else torch.stack((error, -error), -1) * .5
            norm = sigma.square().sum(1, keepdim=True)
            # A normalized negative column bids -|sigma| * neg. Raising
            # its price requires decreasing neg, the same pole shift as
            # increasing pos on a positive column.
            slope = sigma.abs() if self.normalized else sigma
            shift = torch.where(norm > 2.**-40, slope * error[:, None] / norm.clamp_min(2.**-40), 0.)
            def move(old, delta):
                change = (old + delta).clamp(1.e-8, 1.).log() - old.clamp_min(1.e-8).log()
                return torch.where(active[:, None], change, 0.)
            dp, dn = move(pos, .5 * shift), move(neg, -.5 * shift)
            if sparse:
                dw, ds = self.local_change(at, logs, dp, dn, ds, submit, lanes, active)
            else:
                same = dp[:, :, None] * logs[:, :1] + dn[:, :, None] * logs[:, 1:]
                cross = dp[:, :, None] * logs[:, 1:] + dn[:, :, None] * logs[:, :1]
                dw = torch.where(powers >= 0, same, -cross) / logs.square().sum((1, 2), keepdim=True).clamp_min(1.e-6)
            if input_role == 'control':
                # Do not spend a negative rebate by trying to raise it to zero.
                lower = torch.where(active, -z.clamp_min(0.), 0.)
                shift = torch.where(norm > 2.**-40, slope * lower[:, None] / norm.clamp_min(2.**-40), 0.)
                dp, dn = move(pos, .5 * shift), move(neg, -.5 * shift)
            # log(sigmoid(x)) - log(sigmoid(-x)) == x.
            dx = (inverse.index_select(0, slot) @ (dp - dn).unsqueeze(-1)).squeeze(-1)
            return dw, ds[:, None], db, (dx, dp - dn) if with_direction else dx


class SparseCritic(OperatorCritic):
    """K ports per product and per bid, with optional legacy phase inputs."""
    def __init__(self, names, inputs, hidden, *, field_width, forest, phase_width=3):
        from AttentionRF import K, Ports
        super().__init__(names, K, hidden, forest=forest, phase_width=phase_width)
        self.inputs = inputs
        self.field_width = field_width
        n = len(self.names)
        rows = n * hidden
        ids = torch.arange(rows * K).reshape(rows, K) % (inputs - phase_width)
        if field_width:
            ids[:, 4] = inputs - phase_width - field_width + torch.arange(rows) % field_width
        if phase_width:
            ids[:, -3:] = torch.arange(inputs-3, inputs)
        if self.forest and not phase_width:
            # Give every bid access to the same ordered STM frontier.
            # Keep the remaining ports free to price content and focus.
            from AttentionRF import Cortex
            # Eight products cover the eight settings of the proposed
            # leaf and first two resident roots. A fourth bit would enter
            # every product negatively, suppressing an entire larger forest.
            offset = torch.arange(3)
            ids[:, :3] = Cortex.frontier.start + offset
            product = torch.arange(hidden)[:, None]
            self.cost_pi[:, :, :3] = ((product >> offset) % 2) * 2. - 1.
            # Begin with the same partition for each bid. Content and
            # contact ports remain connected and can specialize on credit.
            self.cost_pi[:, :, 3:].zero_()
        self.pi = Ports(inputs, ids, self._parameters.pop("cost_pi"))
        # Each bid sums its own products, never the competing bids.
        cols = torch.arange(K).expand(n, K).clone()
        sigma = self._parameters.pop("cost_sigma")
        if hidden != K:
            sigma = nn.Parameter(sigma[..., :K].contiguous(), requires_grad=False)
        self.sigma = Ports(hidden, cols, sigma)
        self.sigma.candidate_weight.zero_()

    @property
    def cost_pi(self):
        return self.pi.rf_weights

    @property
    def cost_sigma(self):
        return self.sigma.rf_weights

    def align(self, state, prefix):
        """A column number is meaningless without the matching port table."""
        key = prefix + 'operator_names'
        if key not in state:
            return
        if prefix + 'pi.rf_indices' not in state:
            raise ValueError('Dense chooser checkpoint requires retraining with sparse Attention')
        candidate = state.get(prefix + 'pi.candidate_weight')
        if candidate is not None and candidate.size(-1) != self.pi.inputs:
            raise ValueError('incompatible sparse critic input layout')
        if torch.equal(state[key].cpu(), self.operator_names.cpu()):
            return
        old = bytes(state[key].cpu().tolist()).decode().split('\0')
        if len(set(old)) != len(old):
            raise ValueError('ambiguous cost critic checkpoint')
        # Remap established rows by operator name. Restart discovery on
        # a changed menu rather than assigning a nursery to another bid.
        fresh = self.state_dict()
        for name in ('coverage', 'bias', 'pi.rf_indices', 'pi.rf_weights',
                     'sigma.rf_indices', 'sigma.rf_weights'):
            src = state[prefix + name]
            rows = src.reshape(len(old), -1)
            target = fresh[name].to(src).reshape(len(self.names), -1)
            aligned = torch.stack([rows[old.index(op)] if op in old else target[i]
                                   for i, op in enumerate(self.names)])
            state[prefix + name] = aligned.view_as(fresh[name])
        for name, layer in (('pi.', self.pi), ('sigma.', self.sigma)):
            for buf in ('rf_previous', 'rf_stability', 'seats'):
                state[prefix + name + buf] = fresh[name + buf].clone()
            ix, w = (state[prefix + name + k] for k in ('rf_indices', 'rf_weights'))
            state[prefix + name + 'candidate_weight'] = layer.seed(layer.seats.to(ix.device), ix, w)
        state[key] = fresh['operator_names'].clone()

    def columns(self):
        signed = self.sigma.matrix(0, self.hidden)
        return signed[:, None], (1. - signed.abs().sum(0)).clamp_min(0.)

    def evaluate(self, state):
        with torch.autocast(state.device.type, enabled=False):
            logs = self.memberships(state)
            pos, neg = (v.unflatten(-1, (-1, self.hidden)) for v in self.pi.products(logs))
            signed = self.columns()[0][:, 0]
            if self.normalized:
                pos, neg = self._partition(pos, neg)
                q = (pos * signed.relu() - neg * (-signed).relu()).sum(-1)
                return q, logs, pos, neg, q
            z = ((pos-neg) * signed).sum(-1) + self.bias[:, 0] - self.bias[:, 1]
            return z.tanh(), logs, pos, neg, z

    def control(self, width):
        from SigmaPiOperator import cost_pi_inverse
        if not width:
            return self.cost_pi.new_empty(len(self.names), 0, self.hidden)
        w = self.pi.matrix(self.inputs - width - self.phase_width, width)
        return cost_pi_inverse(w.view(len(self.names), self.hidden, width))

    def cortex_control(self, span):
        from SigmaPiOperator import cost_pi_inverse
        width = span.stop - span.start
        w = self.pi.matrix(span.start, width).view(len(self.names), self.hidden, width)
        eye = torch.eye(width, device=w.device, dtype=w.dtype).expand(len(self.names), -1, -1)
        return cost_pi_inverse(torch.cat((w, eye), dim=1))[..., :self.hidden]

    def seen_inverses(self, action, active):
        # Offline trajectory diagnostics expect a full input-shaped answer.
        # The online path consumes only the small field map above.
        return F.pad(self.control(self.field_width), (0, 0, self.inputs-self.field_width-self.phase_width, self.phase_width))

    def selected(self, state, at):
        _, logs, p, n, z = self.evaluate(state)
        row = torch.arange(len(at), device=at.device)
        return logs, p[row, at], n[row, at], z[row, at]

    def local_change(self, at, logs, dp, dn, ds, submit, lanes, active):
        pi = self.pi
        ids = pi.rf_indices.view_as(self.cost_pi)[at]
        if lanes is None:
            lanes = torch.arange(len(at), device=at.device)
        def read(x):
            return x[lanes[:, None, None], ids.clamp_min(0)].masked_fill(ids < 0, 0.)
        a, b = logs.unbind(1)
        left, right = read(a), read(b)
        same = dp[..., None] * left + dn[..., None] * right
        cross = dp[..., None] * right + dn[..., None] * left
        dw = torch.where(self.cost_pi[at] >= 0, same, -cross)
        dw = dw / (left.square() + right.square()).sum(-1, keepdim=True).clamp_min(1.e-6)
        if submit is not None:
            # Route only the few nursery witnesses through full-domain GEMMs.
            op, unit = pi.seats // self.hidden, pi.seats % self.hidden
            mask = ((at[None] == op[:, None]) & active).float()
            gain = logs.square().sum((1, 2)).clamp_min(1.e-6)
            # Simultaneous witnesses share one log row. Reduce their errors
            # before the wide operation, never replicate logs per WFF node.
            scale = mask / mask.sum(1, keepdim=True).clamp_min(1)
            def collapse(value):
                return value.new_zeros(len(unit), len(logs)).index_add_(
                    1, lanes, value[:, unit].T * scale) / gain
            u, v = collapse(dp), collapse(dn)
            submit(pi.candidate_weight, torch.where(pi.candidate_weight >= 0,
                u @ a + v @ b, -(u @ b + v @ a)))
            mask = ((at[None] == self.sigma.seats[:, None]) & active).float()
            submit(self.sigma.candidate_weight, (mask @ ds) / mask.sum(1, keepdim=True).clamp_min(1))
        cols = self.sigma.rf_indices[at]
        return dw, ds.gather(1, cols.clamp_min(0)).masked_fill(cols < 0, 0.)


class AttentionNetwork(nn.Module):
    """The chooser of each round's operator, with layers of its own.

    ``first``, ``tail_proj``, ``proprio_proj`` and ``stm_proj`` are its first
    layer, and ``op_head`` and ``op_bias`` score the menu. The binding and
    STM projections start at zero.
    The shared hidden layer starts sensitive to loop progress through
    proprioception. All operators start tied at the zero ``op_head``.

    Holds non-owning ``weakref`` handles to the shared encoding and to the
    operation layer, whose menu it scores and whose read of the pending
    structure (:func:`TreeRead.read_scores`) it adds.
    """

    #: ``training.localBoundaryCut``: credit ends at what this network observes.
    _cut_observation = False

    def __init__(self, encoding, operation_layer, width=None, sigma_pi=None):
        super().__init__()
        from util import TheXMLConfig
        self.__dict__['_encoding_ref'] = weakref.ref(encoding)
        self.__dict__['_operation_layer_ref'] = weakref.ref(operation_layer)
        #: Whether the first layer and the heads are Sigma/Pi stacks
        #: (``architecture.sigmaPiPredictors``).
        if not TheXMLConfig.training('sigmaPiCostCritic', True):
            raise ValueError('sigmaPiCostCritic=false is retired. Remove the setting to use the Sigma/Pi cost critic.')
        owner = getattr(operation_layer, '_rule_owner', None)
        names = getattr(owner, 'rule_names', None)
        self.sigma_pi_critic = (names is not None) if sigma_pi is None else False
        self.use_sigma_pi = self.sigma_pi_critic or bool(
            TheXMLConfig.get('architecture.sigmaPiPredictors', default=True) if sigma_pi is None else sigma_pi)
        self.width = int(TheXMLConfig.get('architecture.attentionWidth') if width is None else width)
        menu_rows = getattr(operation_layer, '_menu_rows', None)
        menu_size = int(menu_rows.shape[0]) if torch.is_tensor(menu_rows) and menu_rows.numel() else 1
        from LookNetwork import sigma_pi_stack

        def silent(inputs):
            layer = nn.Linear(inputs, self.width, bias=False)
            nn.init.zeros_(layer.weight)
            return layer
        self.has_stm = bool(encoding.stm_width)
        self.cortex = None
        if self.sigma_pi_critic and TheXMLConfig.get('architecture.fourCortices', default=True):
            from AttentionRF import Cortex
            self.cortex = Cortex(encoding)
        if self.use_sigma_pi:
            # Production critic columns directly address SharedEncoding.
            total_in = encoding.fields_width + 8 + encoding.proprio_width + (encoding.stm_width or 0)
            if self.sigma_pi_critic:
                self.width = total_in if self.cortex is None else self.cortex.width
            else:
                self.encoder = sigma_pi_stack(total_in, self.width, self.width, live=True)
            self.stm_proj = None
        else:
            self.first = nn.Linear(encoding.fields_width, self.width)
            self.tail_proj = silent(8)
            self.proprio_proj = silent(encoding.proprio_width)
            self.stm_proj = silent(encoding.stm_width) if encoding.stm_width else None
        if self.sigma_pi_critic:
            self.viterbi_credit = True
        else:
            self._policy_heads(menu_size)
        self._init_outputs(encoding, operation_layer, menu_size)

    def _policy_heads(self, menu_size):
        from LookNetwork import sigma_pi_stack
        from util import TheXMLConfig
        self.idle_head = nn.Parameter(torch.zeros(3, self.width))
        self.idle_bias = nn.Parameter(torch.zeros(3))
        self.progress_idle = nn.Parameter(torch.zeros(4, 3))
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

    def _init_outputs(self, encoding, operation_layer, menu_size):
        from LookNetwork import sigma_pi_stack
        from util import TheXMLConfig
        import os
        self.stm_control = os.environ.get('BASICMODEL_STM_CONTROL', 'natural')
        self.attention_graph = os.environ.get('BASICMODEL_ATTENTION_GRAPH', 'full')
        if self.attention_graph not in ('full', 'compressed'):
            raise ValueError('BASICMODEL_ATTENTION_GRAPH must be full or compressed')
        self.field_delay = 1
        self.downward = None
        self.field_width = 0
        if self.cortex is not None:
            from AttentionRF import SummitHeads
            heads = int(TheXMLConfig.get('architecture.attentionHeads', default=1))
            self.field_width = heads * (encoding.concept_dim + 1)
            self.downward = SummitHeads(self.width, encoding.concept_dim, len(encoding.order_caps), heads)
        elif encoding.concept_dim:
            # Two query directions per conceptual order. Project only onto
            # the packed codebook, so seat churn never resizes parameters.
            orders = len(encoding.order_caps)
            self.field_rank = min(encoding.concept_dim, 32 // orders)
            if not self.field_rank:
                raise ValueError('attentionDownward supports at most 32 conceptual orders')
            self.field_width = 2 * self.field_rank * orders
            from AttentionRF import Downward
            self.downward = (Downward(self.width, self.field_width) if self.sigma_pi_critic else
                             sigma_pi_stack(self.width, self.field_width, min(32, self.width)))
        if self.sigma_pi_critic:
            names = operation_layer._rule_owner.rule_names
            if len(names) != menu_size:
                raise ValueError('Attention menu and cost critic disagree')
            # Only legacy critics append the three phase bits.
            phase_width = 3 if self.cortex is None else 0
            self.critic = SparseCritic(names, self.width + self.field_width + phase_width,
                int(TheXMLConfig.training('sigmaPiCostHidden', 8)), field_width=self.field_width,
                phase_width=phase_width,
                forest=(getattr(operation_layer._rule_owner, 'learned_legality', False)
                        and not TheXMLConfig.get('architecture.parallelWff', default=False)
                        and not operation_layer._rule_owner.motor_output_enabled()))
        # The neutral logit of the downward head (:meth:`emphasis`).
        self.register_buffer('write_start', torch.tensor(
            float(TheXMLConfig.get('architecture.requestReadStart'))), persistent=False)

    #: The range of a Sigma/Pi head's menu scores and emphasis logits, whose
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
        result.viterbi_credit = self.viterbi_credit
        result.use_sigma_pi = self.use_sigma_pi
        for name in ('cortex', 'has_stm', 'sigma_pi_critic', 'field_width', 'field_rank', 'field_delay', 'stm_control', 'attention_graph'):
            if name in self.__dict__:
                result.__dict__[name] = self.__dict__[name]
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
        self._drop_percepts(state_dict, prefix)
        # Discard the retired actuator parameters of older checkpoints.
        for key in tuple(state_dict):
            if key.startswith(prefix + 'motor.'):
                del state_dict[key]
        if self.sigma_pi_critic:
            if any(k.startswith(prefix + 'encoder.') for k in state_dict):
                raise RuntimeError("Compressed Attention checkpoint requires a fresh full-width critic")
            # The child aligns its own named rows before copying parameters.
            return super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                                  missing_keys, unexpected_keys, error_msgs)
        # Drop retired linear cost-table buffers from earlier checkpoints.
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
                # A Sigma has two output literals (for, against) to each
                # menu entry, side by side in its rows, and an offset to each.
                last = f'op_head.stages.{len(self.op_head.stages) - 1}.sigma.'
                menu = ((last + 'weight', 0, 2), (last + 'bias', 0, 2), ('progress_menu', 1, 1))
            else:
                menu = (('op_head', 0, 1), ('op_bias', 0, 1), ('progress_menu', 1, 1))
            for name, axis, rows in menu:
                saved = state_dict.get(prefix + name)
                target = current.get(name)
                if (saved is not None and target is not None
                        and saved.shape == target.narrow(axis, 0, target.size(axis) - rows).shape):
                    extra = target.narrow(axis, target.size(axis) - rows, rows)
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

    def _drop_percepts(self, state, prefix):
        """A model saved while Attention wrote percepts of its own: their
        head is not read, and the critic's columns on them go."""
        own = saved_percepts(state, prefix)
        for key in [key for key in state if key.startswith(prefix + 'write.')]:
            state.pop(key)
        pi = state.get(prefix + 'critic.cost_pi')
        if own and torch.is_tensor(pi):
            state[prefix + 'critic.cost_pi'] = torch.cat(
                (pi[..., :self.width], pi[..., self.width + own:]), -1)

    def units(self, encoded):
        """Attention's hidden state ``h`` ``[B, width]`` from the round's
        shared encoding."""
        if self.cortex is not None:
            raise ValueError("Use the committed conceptual field for Summit Attention")
        if self.use_sigma_pi:
            from LookNetwork import sigma_pi_read
            w = self.critic.cost_pi if self.sigma_pi_critic else self.encoder.stages[0].pi.raw
            parts = [encoded.fields, encoded.tail.detach(), encoded.proprio]
            if self.has_stm:
                parts.append(encoded.stm)
            if self._cut_observation:
                parts = [part.detach() for part in parts]
            cat = torch.cat([part.to(device=w.device, dtype=w.dtype) for part in parts], -1)
            if self.sigma_pi_critic:
                return cat
            # Keep the signed contrast across encoder units. The common
            # neutral membership otherwise dominates a single active seat.
            hidden = sigma_pi_read(self.encoder, cat)
            return F.layer_norm(hidden, (self.width,))
        like = dict(device=self.first.weight.device, dtype=self.first.weight.dtype)
        hidden = self.first(encoded.fields.to(**like))
        hidden = hidden + self.tail_proj(encoded.tail.detach().to(**like))
        hidden = hidden + self.proprio_proj(encoded.proprio.to(**like))
        if self.stm_proj is not None:
            hidden = hidden + self.stm_proj(encoded.stm.to(**like))
        return F.relu(hidden)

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
        # Separate storage for each order: a captured loop takes no aliases.
        basis = unit if self.cortex is not None else self._project(unit)
        directions = tuple(d.clone() for d in basis.split(geo.order_widths))
        # A captured loop writes no state outside itself.
        if not torch.compiler.is_compiling():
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

    def scores(self, h):
        """``[B, R]``: every operator of the menu scored from ``h``."""
        op_layer = self.operation_layer
        R = int(op_layer._menu_rows.shape[0])
        if R == 0:
            return h.new_zeros((h.shape[0], 0))
        if self.use_sigma_pi:
            from LookNetwork import sigma_pi_read
            scores = sigma_pi_read(self.op_head, h).to(h.dtype) * self.SIGMA_PI_LOGIT_SCALE
            head_rows = scores.shape[1]
            scores = scores[:, :R] if R <= head_rows else F.pad(scores, (0, R - head_rows))
            return scores
        head_rows = self.op_head.shape[0]
        if R == head_rows:
            head_w, head_b = self.op_head, self.op_bias
        elif R < head_rows:
            head_w, head_b = self.op_head[:R], self.op_bias[:R]
        else:
            head_w = F.pad(self.op_head, (0, 0, 0, R - head_rows))
            head_b = F.pad(self.op_bias, (0, R - head_rows))
        scores = F.linear(h, head_w.to(h), head_b.to(h))
        return scores

    @staticmethod
    def _pool_coordinates(values, width):
        """Fold coordinate groups into the existing fixed-size local credit record."""
        n = values.size(1)
        size = (n+width-1)//width
        return F.pad(values, (0, size*width-n)).reshape(len(values), size, width).mean(1)

    def attend(self, cortex, stm):
        """Return signed heads, continuous orders and the unmasked operator bank."""
        if cortex.ndim == 3:
            # Read every graph vertex before any selection or inventory bucketing.
            # The codebook already belongs to the graph. No V-by-V parameters.
            from LookNetwork import live_codes
            graph = cortex.detach().float()
            features = self.cortex.compress(graph)
            codes = live_codes(self.encoding._codebook_ref(), self.cortex.rows)
            signed = graph[..., 0] - graph[..., 1]
            with torch.autocast(graph.device.type, enabled=False):
                cue = (signed @ codes.float()) / signed.abs().sum(1, keepdim=True).clamp_min(1.)
        else:
            # Ablation removes the whole-graph read. Keep the same learned
            # parameters and the same phrase reader, including its delayed cue.
            features = cortex
            cue = features.new_zeros(len(features), self.downward.dim)

        requests = stm.heads
        reads = []
        for previous in requests.unbind(1):
            key, valid = stm.nearest(cue + previous[:, :-1], decay=self.stm_control != 'no-decay',
                                     blocked=self.stm_control == 'no-stm')
            point, poles, _ = stm.read(key)
            positive, negative = poles.unbind(1)
            polarity = torch.where((positive == 0) & (negative == 0), 1., positive-negative)
            idea = point[:, :-1] * polarity[:, None]
            order = point[:, -1].clamp(0, self.downward.orders-1)
            read = self.downward.encode(idea, order)
            reads.append(torch.where(valid[:, None], read, 0.))
        memory = torch.cat(reads, 1)
        # Fusion happens here, outside Cortex. Leave the parser occupancy
        # slice untouched. Both output populations see the same observation.
        hidden = torch.cat((features[:, :self.cortex.frontier.stop],
                            self._pool_coordinates(memory, 16),
                            self._pool_coordinates((cue+1.)*.5, 8)), 1)
        heads, orders = self.downward.emit(hidden)
        bank = self._operator_bank(hidden, torch.cat((hidden, memory), 1).detach().float())
        return heads, orders, bank

    def forward(self, cognitive_state, stm=None):
        """Read the live graph on cognition. Standalone callers may
        supply an unseated tree when the state has none."""
        if self.cortex is not None:
            if cognitive_state.forest is not None:
                graph = self.graph_input(*cognitive_state.conceptual_fields())
                if self.attention_graph == 'compressed':
                    graph = self.cortex.compress(graph)
                return self.attend(graph, cognitive_state.forest)[2]
            encoded = self.encoding(cognitive_state, stm)
            hidden = self.cortex(*cognitive_state.conceptual_fields(), encoded)
            field = self.encoding._geometry.take(cognitive_state.conceptual_fields()[0].transpose(0, 1))
            contact, _, _ = self.downward.read(hidden, field.transpose(0, 1), self._directions(hidden))
            return self.decide(encoded, stm, hidden=hidden, contact=contact)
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

    def graph_input(self, current, prior, *, beta=.1, alpha=0.):
        from SensoryField import combine_top_down, world_weight
        field = combine_top_down(current.detach().float(), prior.detach().float(),
                                 b=world_weight(beta), alpha=alpha)
        return field

    def _operator_bank(self, encoded, state):
        cost = None if torch.compiler.is_compiling() else getattr(self.critic, '_compiled_cost', None)
        q, *receipt = self.critic.evaluate(state) if cost is None else cost(self.critic, state)
        logits = -self.SIGMA_PI_LOGIT_SCALE * q
        scores = logits[:, :-1]
        return AttentionRound(scores, encoded,
                              logits[:, -1:].expand(-1, 3), (state, q, *receipt) if self.training else (state, q))

    def decide(self, encoded, stm, phase=None, hidden=None, contact=None):
        """Score a shared committed encoding without running the encoder twice."""
        if self.cortex is not None and hidden is None:
            raise ValueError('Summit requires the committed graph activation')
        units = None if torch.compiler.is_compiling() else getattr(self, '_compiled_units', None)
        h = hidden if hidden is not None else (self.units(encoded) if units is None else units(self, encoded))
        if self.sigma_pi_critic:
            if phase is None:
                phase = h.new_zeros(len(h), self.critic.phase_width)
            if self.downward is not None and contact is None:
                contact = self.field_read(encoded.fields)
            contact = () if contact is None else (contact,)
            pieces = (h, *contact) if self.cortex is not None else (h, *contact, phase.to(h))
            state = torch.cat(pieces, 1).detach().float()
            return self._operator_bank(encoded, state)
        idle = None if self.idle_head is None else F.linear(h, self.idle_head, self.idle_bias)
        scores = self.scores(h)
        return AttentionRound(scores, encoded, idle, self.predict_value(h))



def install(model):
    """Install ``model.attention.network`` when the shared encoding and the operation layer exist."""
    model.attention.network = None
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
        with torch.no_grad():
            group = torch.arange(net.width, device=device)
            words, pending = ((group // period % 2 * 2 - 1).to(net.first.bias)
                              for period in (1, 2))
            projection = net.proprio_proj.weight
            projection[:, layout['words_left']] = 4 * words
            projection[:, layout['unit_pending']] = 4 * pending
            net.first.bias.copy_(-2 * (words + pending + 2))
    model.attention.network = net
    if net.sigma_pi_critic and getattr(model, 'ltm', None) is not None:
        # Install columns before checkpoint import, even for evaluation.
        from IdentityCredit import configure
        configure(model.ltm, net.critic, getattr(model, '_inverse_session', None))
    return net
