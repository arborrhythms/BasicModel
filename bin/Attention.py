"""A sentence's reading: the words its rounds pushed, the looks that found
them, and the occurrence policy that selects each look's word.

A look is a request over concepts carried down onto the sentence's percept
bank (:mod:`Salience`, :mod:`SentenceAttends`); what it returns is put on the
STM tree by ``enqueue``. The record here is what the readers of a reading read:
which words were pushed and with what key, which looks had alternatives, and
how many looks were taken.
"""
from typing import NamedTuple
import torch
from torch import nn
import torch.nn.functional as F
import DebugTrace


class Reading(NamedTuple):
    """A sentence's reading. ``actions`` holds the word each look took (-1
    where it took none); ``alternatives`` marks a look whose word was drawn
    from several eligible words, a departure's menu."""
    values: torch.Tensor              # [B, W, D] each pushed word's key
    accepted: torch.Tensor            # [B, W] taken: pushed
    descended: torch.Tensor           # [B, W] read whole with no word concept
    actions: torch.Tensor             # [B, looks] the word each look took
    alternatives: torch.Tensor        # [B, looks] had multiple eligible occurrences
    probabilities: torch.Tensor       # [B, looks] the draw's probability
    poles: torch.Tensor               # [B, W, 2] each word's evidence
    looks: torch.Tensor               # [B] looks taken


class LookHistory(NamedTuple):
    """Fixed-size occurrence choices carried between compose rounds."""
    turn: torch.Tensor
    actions: torch.Tensor
    alternatives: torch.Tensor
    probabilities: torch.Tensor

    def append(self, index, alternative, probability):
        column = self.turn.reshape(1, 1).expand(len(index), 1)
        return LookHistory(
            self.turn + 1,
            self.actions.scatter(1, column, index[:, None]),
            self.alternatives.scatter(1, column, alternative[:, None]),
            self.probabilities.to(probability).scatter(1, column, probability[:, None]))


class RoundHistory(NamedTuple):
    """One row per grammar round, including the done after the final budgeted look."""
    action: torch.Tensor
    eligible: torch.Tensor
    probability: torch.Tensor
    proposal: torch.Tensor
    logits: torch.Tensor
    scores: torch.Tensor
    # The fragment of the round's look and the compose rule the round took,
    # each ``-1`` where none; and whether the round took ``enqueue``.
    fragment: torch.Tensor
    rule: torch.Tensor
    push: torch.Tensor
    # Whether the round's choice could not run (learned legality).
    failed: torch.Tensor

    @classmethod
    def empty(cls, keys, budget, operators):
        rows = (budget + 1, len(keys))
        return cls(keys.new_full(rows, -1, dtype=torch.long), keys.new_zeros(rows, dtype=torch.bool),
                   keys.new_zeros(rows), keys.new_zeros(rows),
                   keys.new_zeros((*rows, operators)), keys.new_zeros((*rows, operators)),
                   keys.new_full(rows, -1, dtype=torch.long), keys.new_full(rows, -1, dtype=torch.long),
                   keys.new_zeros(rows, dtype=torch.bool), keys.new_zeros(rows, dtype=torch.bool))

    def record(self, turn, choice):
        index = turn.reshape(1)
        return RoundHistory(*(column.to(choice[name]).index_copy(0, index, choice[name].unsqueeze(0))
                              for name, column in zip(self._fields, self)))

    def choice(self, turn):
        values = {name: column[turn] for name, column in zip(self._fields, self)}
        action = values['action']
        return dict(values, look=action == 0, looks=(action == 0) | (values['fragment'] >= 0))


class StageHistory(NamedTuple):
    """Policy columns in percept, concept, motor order. Last logit is idle."""
    actions: torch.Tensor
    logits: torch.Tensor
    probability: torch.Tensor
    proposal: torch.Tensor
    failed: torch.Tensor

    @classmethod
    def empty(cls, keys, budget, operators):
        shape = (budget + 1, len(keys), 3)
        return cls(keys.new_full(shape, -1, dtype=torch.long),
                   keys.new_zeros((*shape, operators + 1)), keys.new_zeros(shape),
                   keys.new_zeros(shape), keys.new_zeros(shape, dtype=torch.bool))

    def record(self, turn, values):
        return StageHistory(*(col.to(v).index_copy(0, turn.reshape(1), v[None])
                              for col, v in zip(self, values)))


def stage_choices(scores, legal, idle, available, opened, push_open,
                  looks, pushes, trees, reverses, act, temperature, cost_critic=False, parallel=False, parallel_close=None, head_pressure=None, *, replay_action=None, balance_intake=False, rising=None):
    """Draw the round's grammar action. Done cancels work."""
    width = scores.size(-1)
    col = torch.arange(width, device=scores.device)
    percept = (col == 0) | ((col >= 2) & (col < looks))
    motor = (col == 1) | (col == act)
    # Rows whose supplied action is a stroke, where the motor is a drive
    # beside the grammar and no column of its draw.
    spoken = None
    replayed_push = None
    replayed_bypass = None

    def draw(mask, enabled):
        valid = legal & mask & enabled[:, None]
        if rising is not None:
            # Only idle is available while the first whole rises. Report
            # that same distribution to credit and to replay.
            valid = valid & ~rising[:, None]
        idle_score = idle[:, 1:2].to(scores)
        logits = torch.cat((scores.masked_fill(~valid, -torch.inf), idle_score), -1).float()
        sampling = logits
        if temperature > 0:
            sampling = logits / temperature
            noise = torch.empty_like(sampling).exponential_().clamp_min(torch.finfo(sampling.dtype).tiny).log()
            action = (sampling - noise).argmax(-1)
        else:
            action = logits.argmax(-1)
        if replay_action is not None:
            supplied = enabled & (replay_action >= 0) & (replay_action < width)
            action = torch.where(supplied, replay_action, action)
            if spoken is not None:
                # The grammar rests while the supplied stroke is made.
                action = torch.where(spoken, width, action)
            if replayed_push is not None:
                # Implicit intake replaces the explicit enqueue command.
                action = torch.where(replayed_push, width, action)
            if replayed_bypass is not None:
                # The grammar rests while a replayed look/fragment/stroke runs.
                action = torch.where(replayed_bypass, width, action)
            if rising is not None:
                action = torch.where(rising, width, action)
        def selected(x):
            return x.softmax(-1).gather(1, action[:, None])[:, 0]
        prob = selected(logits)
        proposal = (selected(sampling.detach()).clamp_min(torch.finfo(logits.dtype).tiny).reciprocal()
                    if temperature > 0 else torch.zeros_like(prob))
        if replay_action is not None:
            # A supplied choice was not drawn and has no chance to correct for.
            rested = supplied if replayed_bypass is None else (supplied | replayed_bypass)
            proposal = torch.where(rested, 0., proposal)
        return action, logits, prob, proposal

    # Summit pressure is a continuous output, independent of the old
    # motor column (which remains addressable for legacy checkpoints).
    can_emit = act < width
    rest = idle[:, 2]
    if head_pressure is not None:
        drive = head_pressure
        gain = torch.where(opened, drive, 0.)
        if replay_action is not None:
            # Replay cannot synthesize a motor address or pressure.
            bypass = (replay_action == act) | (replay_action == 0) | ((replay_action >= 2) & (replay_action < looks))
            replayed_bypass = opened & bypass
            replay_action = torch.where(bypass, -1, replay_action)
    else:
        drive = scores[:, act] if can_emit else torch.zeros_like(scores[:, 0])
        strokes = opened & legal[:, min(act, width-1)] & can_emit
        gain = torch.where(strokes, (drive - rest).clamp(0, 1), 0.)
        if replay_action is not None and can_emit:
            spoken = strokes & replay_action.eq(act)
            gain = torch.where(spoken, 1., gain)
    if replay_action is not None and trees > pushes:
        replayed_push = opened & replay_action.eq(pushes)
    grammar = ~percept & (col != act)
    # Sensory activation and STM intake are automatic. Neither look/fragment
    # nor enqueue is a grammar command.
    legal = legal & ~percept
    if trees > pushes:
        grammar = grammar & (col != pushes)
        legal = legal & (col != pushes)
    if head_pressure is not None:
        legal = legal & (col != act)
    if parallel:
        # A forest must still be reduced after intake drains.
        if torch.is_tensor(parallel_close):
            legal = legal & ((col != 1) | parallel_close[:, None])
        legal = legal & ((col != 1) | ~available[:, None])
    elif push_open is not None:
        legal = legal & ((col != 1) | ~push_open[:, None])
    required = opened if head_pressure is not None else opened & ~(gain > 0)
    if parallel:
        # Independent intake can be the only work this round.
        required = required & ~available & (legal & grammar).any(-1)
    elif push_open is not None:
        required = required & ~push_open
    hold = idle[:, 1] if cost_critic else torch.maximum(idle[:, 1], drive)
    hold = hold.masked_fill(required, -torch.inf)
    if rising is not None:
        hold = torch.where(rising, 0., hold)
    exhausted = required & ~(legal & grammar).any(-1)
    legal = legal | (exhausted[:, None] & (col == 1))
    idle = torch.stack((idle[:, 0], hold, rest), -1)
    c = draw(grammar, opened)
    action, logits, prob, proposal = c
    done = action.eq(1) | ~opened
    push = (opened & ~done & push_open) if push_open is not None else torch.zeros_like(done)
    read = torch.zeros_like(done)
    if head_pressure is None:
        gain = torch.where(done, 0., gain)
    silent = torch.full_like(action, width)
    motor_action = silent if head_pressure is not None else torch.where(gain > 0, act, silent)
    push_col = pushes if trees > pushes else width
    actions = torch.stack((torch.where(push, push_col, silent), action,
                           torch.where(done, 1, motor_action)), 1)
    def report(mask, quiet):
        return torch.cat((scores.masked_fill(~mask, -torch.inf), quiet[:, None]), -1).float()
    intake = torch.zeros_like(col, dtype=torch.bool)
    heads = torch.stack((report(intake, idle[:, 0]), logits, report(motor, rest)), 1)
    one, zero = torch.ones_like(prob), torch.zeros_like(prob)
    stages = StageHistory(actions, heads, torch.stack((one, prob, one), 1),
                          torch.stack((zero, proposal, zero), 1), torch.zeros_like(actions, dtype=torch.bool))
    if DebugTrace.on():
        DebugTrace.write('choice', action=action, look=read, push=push, legal=legal)
    return dict(stages=stages, action=action, look=read, looks=read, replay=replay_action,
                fragment=torch.full_like(action, -1), push=push, stroke=gain > 0,
                motor_gain=gain, continuous_motor=head_pressure is not None, tree=torch.where((action >= trees) & (action < reverses), action-trees, -1),
                reverse=torch.where((action >= reverses) & (action < width), action-reverses, -1),
                rule=torch.where((action >= looks) & (action < pushes), action-looks, -1),
                eligible=torch.isfinite(logits).sum(-1) > 1, probability=prob, proposal=proposal,
                logits=scores.masked_fill(~legal, -torch.inf), scores=scores)


class ComposeRounds(NamedTuple):
    """Operator history and the streams that have already taken done."""
    turn: torch.Tensor
    closed: torch.Tensor
    history: RoundHistory
    #: Proprioception's rows ``[B, Proprioception.SEATS]`` as the round's
    #: operator finds them: the record of the last round. Silent before a
    #: row's first round.
    seats: torch.Tensor
    stages: StageHistory | None = None
    value: torch.Tensor | None = None

    @classmethod
    def empty(cls, keys, budget, operators, pipeline=False):
        from Proprioception import SEATS
        return cls(keys.new_zeros((), dtype=torch.long), keys.new_zeros(len(keys), dtype=torch.bool),
                   RoundHistory.empty(keys, budget, operators), keys.new_zeros((len(keys), SEATS)),
                   StageHistory.empty(keys, budget, operators) if pipeline else None)

    def choose(self, chooser, scores, left, *, open_rows=None, push_open=None, tree_open=None,
               reverse_open=None, learned_legality=False, rule_exec=None, **options):
        """One round's choice among Attention's ``scores`` ``[B, R]`` of the
        menu. Returns the rounds after it, the choice, the
        rows that make a look, the compose rule each row took (``-1``
        none), the rows that push and the tree operator each row took
        (``-1`` none). A row's rounds end by ``done`` (Alec,
        2026-12-04): under hard legality, a row that makes no look, takes no
        rule, does not push and takes no tree operator is closed, and its
        action at this round is ``done`` whatever was named for it; under
        learned legality, only ``done`` or closed rows end the stream while
        illegal choices execute as no-ops marked in ``choice['failed']``.
        ``open_rows`` ``[B]``: the rows with a turn left, where a rule can be
        taken (every row where not given). ``push_open`` ``[B]``: the rows
        where ``enqueue`` can be taken (none where not given). ``tree_open``
        ``[B, T]``: where each tree operator can be taken (none where not
        given). ``rule_exec`` ``[B, C]``: optional execution-time arity check
        applied after the chooser picks freely under ``learned_legality``."""
        choice = chooser.choose_look(
            scores, left, push_open=push_open, tree_open=tree_open, reverse_open=reverse_open,
            open_rows=open_rows, learned_legality=learned_legality, draw=True, **options)
        rows = left & choice['looks']
        rule = choice['rule'] if self.stages is not None else torch.where(rows, -1, choice['rule'])
        if open_rows is not None:
            rule = torch.where(open_rows, rule, -1)
        none = torch.full_like(rule, -1)
        rule_failed = torch.zeros_like(rows)
        if rule_exec is not None:
            rule_ok = (rule >= 0) & rule_exec.to(rule.device).gather(1, rule.clamp_min(0)[:, None])[:, 0]
            rule_failed = (rule >= 0) & ~rule_ok
            rule = torch.where(rule_ok, rule, none)
        push = choice['push'] & push_open if push_open is not None else torch.zeros_like(rows)
        tree = none
        if tree_open is not None:
            taken = choice['tree'].clamp_min(0)[:, None]
            tree = torch.where((choice['tree'] >= 0) & tree_open.gather(1, taken)[:, 0], choice['tree'], none)
        reverse = none
        raw_rev = choice.get('reverse', none)
        if reverse_open is not None:
            taken_r = raw_rev.clamp_min(0)[:, None]
            reverse = torch.where((raw_rev >= 0) & reverse_open.gather(1, taken_r)[:, 0], raw_rev, none)
        stages = self.stages
        if stages is not None:
            row_open = torch.ones_like(rows) if open_rows is None else open_rows
            ends = ~row_open | choice['action'].eq(1)
            stroke = choice['stroke']
            if tree_open is not None and options['pipeline'][1] >= 0 and not choice.get('continuous_motor', False):
                room = tree_open[:, options['pipeline'][1]]
                stroke = stroke & room
                if 'motor_gain' in choice:
                    choice['motor_gain'] = torch.where(room, choice['motor_gain'], 0.)
            choice['acting'] = choice.get('motor_gain', stroke)
            failed = (rule_failed | (choice['push'] & ~push) | ((choice['tree'] >= 0) & (tree < 0))
                      | ((raw_rev >= 0) & (reverse < 0)))
            failures = torch.stack((choice['looks'] & ~rows, failed, choice['stroke'] & ~stroke), -1)
            stages = stages.record(self.turn, choice['stages']._replace(failed=failures))
            if 'motor_gain' not in choice:
                failed = torch.where(choice['stroke'], failures[:, 2], failed)
            choice['penalties'] = failures.long().sum(-1)
        elif learned_legality:
            row_open = torch.ones_like(rows) if open_rows is None else open_rows
            ends = ~row_open | choice['action'].eq(1)
            failed = row_open & ~ends & ((choice['looks'] & ~rows) | rule_failed | (choice['push'] & ~push)
                                         | ((choice['tree'] >= 0) & (tree < 0)) | ((raw_rev >= 0) & (reverse < 0)))
        else:
            ends = ~(rows | (rule >= 0) | push | (tree >= 0) | (reverse >= 0))
            failed = torch.zeros_like(rows)
        choice = dict(choice, action=torch.where(ends, 1, choice['action']), look=choice['look'] & ~ends,
                      close=ends | choice['action'].eq(1),
                      looks=choice['looks'] & ~ends, fragment=torch.where(ends, none, choice['fragment']),
                      rule=rule, push=push, tree=tree, reverse=reverse, failed=failed)
        history = self.history.record(self.turn, choice)
        return ComposeRounds(self.turn + 1, self.closed | ends, history, self.seats, stages), choice, rows, rule, push, tree


class SentenceReading:
    """One path's reading of a sentence, advanced look by look."""
    def __init__(self, chooser, keys, spans, known, poles, limit, width, history, *,
                 delimiters=None, action_width=None):
        self.chooser, self.keys, self.spans = chooser, keys, spans
        self.known, self.native_poles, self.limit = known, poles, limit
        # The units the cut stands alone.
        self.delimiters = torch.zeros_like(known) if delimiters is None else delimiters
        self.width = width
        self.accepted = torch.zeros_like(known)
        self.descended = torch.zeros_like(known)
        self.values = torch.zeros_like(keys)
        actions, alternatives, probabilities = history
        self.action_width = actions.shape[1] if action_width is None else action_width
        self.history = LookHistory(spans.new_zeros((), dtype=torch.long), actions.clone(),
                                   alternatives.clone(), probabilities.clone())
        self.taken = 0

    def record(self, index, pushed):
        """The word ``index`` pushed where ``pushed``."""
        at = torch.arange(self.known.shape[1], device=index.device)[None] == index[:, None]
        picked = at & pushed[:, None]
        self.accepted = self.accepted | picked
        self.values = torch.where(picked[..., None], self.keys, self.values)

    @property
    def poles(self):
        """The native evidence, with a positive witness for each word first read whole."""
        return torch.where(self.descended[..., None],
            torch.stack((torch.ones_like(self.known), torch.zeros_like(self.known)), -1).to(self.keys),
            self.native_poles).detach()

    def reading(self):
        W = self.known.shape[1]
        _, actions, alternatives, probabilities = self.history
        looks = actions.ge(0).sum(1)
        # Keep public replay columns at their configured width. The live
        # compose loop only carries the turns admitted for this batch.
        padding = (0, self.action_width - actions.shape[1])
        reading = Reading(self.values, self.accepted, self.descended,
            F.pad(actions, padding, value=-1), F.pad(alternatives, padding),
            F.pad(probabilities, padding),
            self.poles, looks)
        pad = self.width - W
        return reading._replace(values=F.pad(reading.values, (0, 0, 0, pad)),
            accepted=F.pad(reading.accepted, (0, pad)), descended=F.pad(reading.descended, (0, pad)),
            poles=F.pad(reading.poles, (0, 0, 0, pad)))


def occurrence_probabilities(scores):
    """The request's categorical distribution over this look's live occurrences."""
    live = torch.isfinite(scores)
    logits = scores.masked_fill(~live, -torch.inf)
    logits = torch.where(live.any(-1, keepdim=True), logits, 0.)
    return logits.softmax(-1) * live


def select_occurrence(probabilities, *, sample, replay=None):
    """Sample the policy in training, take its mode in evaluation, and draw equal modes fairly."""
    if probabilities.shape[-1] == 0:
        return torch.full((probabilities.shape[0],), -1, dtype=torch.long, device=probabilities.device)
    weights = probabilities.detach()
    live = weights.any(-1, keepdim=True)
    if not sample:
        weights = (weights == weights.amax(-1, keepdim=True)).to(weights) * live
    if (
        not torch.compiler.is_compiling()
        and replay is not None
        and bool(((replay >= 0) | ~live[:, 0]).all())
    ):
        index = torch.where(replay >= 0, replay.to(dtype=torch.long, device=weights.device), -1)
    else:
        # An empty row has no draw. A temporary unit mass keeps the batched sampler defined.
        index = torch.multinomial(torch.where(live, weights, 1.), 1).squeeze(1)
        index = torch.where(live[:, 0], index, -1)
        if replay is not None:
            # A supplied reading may explicitly request a word absent from the policy.
            index = torch.where(replay >= 0, replay, index)
    return index


def read_code_field(codes, valid=None):
    """Nonlinear order-independent field read with the original word carrier.

    Both Boolean reductions are available in alternating code coordinates.
    The fixed coordinate packing introduces no weights or extra capacity;
    each binding learns its own projections before this paired field read.
    """
    bounded=codes.tanh()
    valid=(codes.detach().abs().sum(-1)>0) if valid is None else valid
    pos=bounded.clamp_min(0);neg=(-bounded).clamp_min(0)
    # Silent padding is absent, not false evidence for every word.
    conjunction=torch.stack((torch.where(valid[...,None],pos,1.).amin(1),
                             torch.where(valid[...,None],neg,0.).amax(1)),-1)
    disjunction=torch.stack((torch.where(valid[...,None],pos,0.).amax(1),
                             torch.where(valid[...,None],neg,1.).amin(1)),-1)
    pair=torch.where((torch.arange(codes.shape[-1],device=codes.device)%2==0)[None,:,None],conjunction,disjunction)
    read=(pair[...,0]-pair[...,1])*valid.any(1)[:,None]
    return bounded+read[:,None]


class BracketKeys:
    """Pure detached read helpers shared by typed brackets and answer recall."""
    @staticmethod
    def _pool(sub):
        """Detached mean-over-slots content vector ``[B, D]`` (or ``None``)
        from a SubSpace / event tensor. Empty / shapeless -> ``None``."""
        if sub is None:
            return None
        ev = sub.materialize() if hasattr(sub, "materialize") else sub
        if ev is None or not torch.is_tensor(ev):
            return None
        if ev.dim() == 2:
            ev = ev.unsqueeze(1)
        if ev.dim() != 3 or int(ev.shape[1]) == 0:
            return None
        return ev.detach().mean(dim=1)                       # [B, D]


    @staticmethod
    def _span_keys(percept_ev, spans):
        """Per-span detached pooled percept content ``[B, K, D]`` from the
        ``[start, end)`` atom brackets ``spans`` ``[B, K, 2]``."""
        Np = int(percept_ev.shape[1])
        pos = torch.arange(Np, device=percept_ev.device)     # [Np]
        s = spans[..., 0:1]                                  # [B, K, 1]
        e = spans[..., 1:2]
        mask = (pos.view(1, 1, Np) >= s) & (pos.view(1, 1, Np) < e)  # [B,K,Np]
        m = mask.to(percept_ev.dtype)
        denom = m.sum(dim=-1, keepdim=True).clamp_min(1.0)   # [B, K, 1]
        keys = torch.einsum('bkn,bnd->bkd', m,
                            percept_ev.detach()) / denom      # [B, K, D]
        return keys

    @staticmethod
    def superposition_scale(temperature):
        """Attention-only logit scale; compose exploration does not use it."""
        return 1.0 - min(1.0, max(0.0, float(temperature or 0.0)))


class SummitDecision(NamedTuple):
    """One round's selection and the unchanged snapshot used by descent."""
    eligible: torch.Tensor
    peak: object
    snapshot_tree: object
    step: torch.Tensor
    leaf: object
    scheduled: tuple


class Attention(nn.Module):
    """One model-level owner of the operator kernels, chooser and critic.

    CognitiveState travels in the lane carry. Storing it on the module
    would leak observations across concurrent walks and captured steps.
    """

    def __init__(self):
        super().__init__()
        from Language import SentenceTrace
        self.trace = SentenceTrace()
        self.syntax = nn.ModuleDict()
        self.network = None

    def forward(self, cortex, STM):
        """Compact attention. Grammar legality and sampling follow this read."""
        return self.network.attend(cortex, STM)

    def build_router(self, symbols, grammar, size):
        from Language import LanguageLayer, TheXMLConfig, _assert_retired_chart_knobs_absent
        _assert_retired_chart_knobs_absent()
        self.router = LanguageLayer(
            n_input=size, n_output=size, hidden_dim=symbols._resolve_hidden_dim(size),
            feature_dim=symbols.muxedSize, max_depth=max(size - 1, 1),
            temperature=float(TheXMLConfig.get("architecture.composeTemperature", 0.0)))
        self.router.grammar = grammar

    def bind(self, symbols, stm):
        from Language import OperatorControl
        self.control = OperatorControl(symbols, stm=stm, router=self.router)

    def attach_operators(self, symbols):
        """Wire the loaded grammar by arity after home-space kernels exist."""
        from Language import (TheGrammar, GRAMMAR_LAYER_CLASSES, _dispatch_method_name_for_rule,
                              _BinaryGrammarOpAdapter, _UnaryGrammarOpAdapter)
        router = self.router
        # Group: (space_role, arity) -> list of (rule_id, layer, rule_name)
        #
        # Only compose rules (rules_upward) participate in the
        # forward-direction wiring: each one becomes an op the router
        # can dispatch in ``compose()``. Generate rules (rules_downward
        # — bodies like ``S, S = lower(S)``) describe the *reverse*
        # operation of the same op, not a separate op. Their arity counts
        # the LHS multi-output -- e.g. ``S, S = lower(S)`` has body arity
        # 1 but the underlying layer is binary, so attaching it again as
        # a unary op would call ``LowerLayer.forward(x)`` with one
        # argument and trip the layer's binary kernel.
        by_space_role_arity = {}
        field_expressions = []
        n_upward = len(TheGrammar.rules_upward)
        for rule_id in range(n_upward):
            rule = TheGrammar.rules_upward[rule_id]
            space_role = rule.space_role
            arity = int(rule.arity)
            if arity not in (1, 2):
                continue
            rule_name = rule.method_name
            # Declared field expressions also have nodes of their own arity in STM.
            stm_field = getattr(rule, 'stm_field', False)
            if (not rule_name or (rule.mandatory and rule_name != 'interpret')
                    or (getattr(GRAMMAR_LAYER_CLASSES.get(rule_name), 'field_only', False)
                        and not stm_field)):
                continue
            layer = symbols._resolve_rule_layer(
                space_role, _dispatch_method_name_for_rule(rule))
            if layer is None:
                continue
            for candidate in getattr(layer, 'candidates', (layer,)):
                if stm_field:
                    field_expressions.append(((space_role, arity), (rule_id, candidate, rule_name)))
                else:
                    by_space_role_arity.setdefault((space_role, arity), []).append(
                        (rule_id, candidate, rule_name))

        # plan \xa76: collapse CS and SS into a single reduction space_role in CS.
        # Instead of attaching one layer per (space_role, arity), aggregate every
        # entry of a given arity ACROSS space_roles into a single attach call under
        # the conceptual reduction space_role 'CS'. ``op_space_roles`` / ``op_names`` still
        # carry the .grammar-declared metadata, so the merged binary layer
        # (OperationSelectionLayer) keeps each op's original space_role
        # tag for lift/lower (CS<->SS) role identification; ops, rule_ids,
        # op_names and op_space_roles are concatenated in lockstep so op order
        # stays aligned with rule_id order. Group by arity only, with a
        # stable (space_role, original-order) ordering for determinism.
        REDUCE_SPACE_ROLE = 'CS'
        by_arity = {}
        # Local binary indices occur in stored programs. Append the newly
        # admitted field rules after the existing catalogue.
        groups = sorted(by_space_role_arity.items())
        groups.extend((key, (entry,)) for key, entry in field_expressions)
        for (space_role, arity), entries in groups:
            for rule_id, layer, name in entries:
                if arity == 2:
                    op = _BinaryGrammarOpAdapter(layer)
                else:
                    op = _UnaryGrammarOpAdapter(layer)
                by_arity.setdefault(arity, {
                    "ops": [], "rule_ids": [], "op_names": [],
                    "op_space_roles": [],
                })
                bucket = by_arity[arity]
                bucket["ops"].append(op)
                bucket["rule_ids"].append(rule_id)
                bucket["op_names"].append(name)
                # preserve the op's *original* space_role letter as the role label
                bucket["op_space_roles"].append(space_role)
        for arity, bucket in sorted(by_arity.items()):
            if arity == 1:
                router.attach_unary_ops(
                    ops=bucket["ops"], rule_ids=bucket["rule_ids"],
                    op_names=bucket["op_names"], op_space_roles=bucket["op_space_roles"],
                    space_role=REDUCE_SPACE_ROLE)
            else:
                router.attach_layer_ops(
                    ops=bucket["ops"], rule_ids=bucket["rule_ids"],
                    op_names=bucket["op_names"], op_space_roles=bucket["op_space_roles"],
                    space_role=REDUCE_SPACE_ROLE)

        if router.operation_layer is None:
            router.attach_unary_ops(ops=(), rule_ids=(), space_role='CS')

        # plan \xa76: plumb the conceptual-reduction round floor onto the
        # router. bindingDepth lives on the model (Models.py), not on
        # SymbolSubSpace, and is not cleanly reachable here within ~2 attribute
        # hops -- so leave the LanguageLayer default of 1. ``max(1, N-1) ==
        # N-1`` reproduces the pre-collapse round count, making the floor a
        # harmless no-op until/unless a host wires bindingDepth through.
        _co = getattr(symbols, 'bindingDepth', None)
        if _co is not None:
            router.subsymbolic_order = int(_co)

    @staticmethod
    def state(**fields):
        from CognitiveState import CognitiveState
        return CognitiveState(**fields)

    def ascend(self, walk, cognitive, *, tree=None, routes=None):
        """Finalize conceptual orders after graph temporary-node spreading and MTM return."""
        owner = walk.model._concept_owner() if hasattr(walk.model, '_concept_owner') else None
        if owner is not None and getattr(owner, 'bind_links', None) is not None:
            cognitive = owner.bind_links.spread(cognitive)
        cognitive = (walk.model.mtm.summit_coactivate(cognitive) if tree is None
                     else tree.ascend(cognitive))
        if cognitive.forest is not None or not self.network.cortex.incremental:
            return cognitive, None
        fields = self.network.cortex.ascend(*cognitive.conceptual_fields(), routes=routes,
            beta=walk.model.expectation_beta, alpha=float(getattr(walk.model, 'attention_alpha', 0.0)))
        return cognitive, fields

    def read(self, walk, cognitive, held_stack, leaf, inputs, open_rows, critic, ac=None, seats=None):
        """Coactivate the current field before the cortex reads it."""
        if ac is None:
            owner = walk.model._concept_owner() if hasattr(walk.model, '_concept_owner') else None
            if owner is not None and getattr(owner, 'bind_links', None) is not None:
                cognitive = owner.bind_links.spread(cognitive)
            cognitive = walk.model.mtm.summit_coactivate(cognitive)
        else:
            cognitive, fields = ac
        net = self.network
        summit = getattr(net, 'cortex', None)
        if summit is not None and inputs.state.forest is not None:
            field = net.graph_input(*cognitive.conceptual_fields(), beta=walk.model.expectation_beta,
                                    alpha=float(getattr(walk.model, 'attention_alpha', 0.0)))
            cortex = summit.compress(field) if net.attention_graph == 'compressed' else field
            heads, orders, operation = self(cortex, inputs.state.forest)
            source = field.flatten(1)
            session = getattr(walk.model, '_inverse_session', None)
            if (net.training and session is not None and session.active
                    and getattr(session, '_td', None) is not None and not torch.compiler.is_compiling()):
                session._td.cortex_source['latest'] = source
            return operation.encoded, operation, (source, heads, orders), operation.encoded
        highlight = ()
        # The pump has already read its active percept window. Only the
        # separate look network consumes the padded percept projection.
        encoded = net.encoding(cognitive, held_stack, include_percepts=False, leaf=leaf,
                               temporal=summit is not None and cognitive.temporal_enabled)
        prepared = ()
        hidden = None
        if getattr(net, 'downward', None) is not None:
            units = None if torch.compiler.is_compiling() else getattr(net, '_compiled_units', None)
            if summit is None:
                hidden = net.units(encoded) if units is None else units(net, encoded)
            else:
                session = getattr(walk.model, '_inverse_session', None)
                if ac is not None and fields is not None:
                    hidden = summit.finish(fields, encoded, None, open_rows)
                    source = fields[0].detach().flatten(1)
                else:
                    hidden = summit(*cognitive.conceptual_fields(), encoded, None, open_rows,
                                beta=walk.model.expectation_beta,
                                alpha=float(getattr(walk.model, 'attention_alpha', 0.0)))
                    from SensoryField import combine_top_down, world_weight
                    world, mind = (t.detach().float() for t in cognitive.conceptual_fields())
                    source = combine_top_down(world, mind, b=world_weight(walk.model.expectation_beta),
                                              alpha=float(getattr(walk.model, 'attention_alpha', 0.0))).flatten(1)
                if (net.training and session is not None and session.active
                        and getattr(session, '_td', None) is not None
                        and not torch.compiler.is_compiling()):
                    session._td.cortex_source['latest'] = source.detach()
            if summit is not None:
                field = net.encoding._geometry.take(inputs.current.transpose(0, 1))
                previous = None
                if inputs.state.temporal_enabled:
                    ideas, orders = inputs.state.unpack_point(inputs.state.points_at())
                    previous = net.downward.encode(ideas, orders)
                contact, emphasis, heads = net.downward.read(
                    hidden, field.transpose(0, 1), walk._downward_basis, previous=previous, separate=True,
                    beta=walk.model.expectation_beta, alpha=float(getattr(walk.model, 'attention_alpha', 0.0)))
                highlight = (source, heads, emphasis)
            else:
                read = None if torch.compiler.is_compiling() else getattr(net, '_compiled_downward', None)
                contact, emphasis = (read or type(net).downward_read)(
                    net, hidden, encoded.fields, walk._downward_basis)
                highlight = (emphasis,)
            prepared = (hidden, contact) if critic else (None, hidden, contact)
        return encoded, prepared, highlight, hidden

    @staticmethod
    def examine(walk, inputs, carry):
        """Select a transient Summit field before AC, never overwrite waking inputs."""
        s = walk._walk_state
        reading = inputs
        if carry.compilation is not None and carry.compilation.examination is not None:
            from HostReads import free
            page = carry.compilation.examination
            if not free(page.image.simulated) or page.image.simulated.any():
                hypothetical = page.read(s.owner, s.bank.row_ids)
                field = torch.where(hypothetical.simulated[:, None, None],
                                    hypothetical.field.to(inputs.current), inputs.current)
                # Visible to this single choice, never the waking pump or its receipts.
                reading = inputs.with_cognitive(inputs.cognitive_state().with_symbols(field))
        return reading

    def step(self, walk, ascent, state, incoming, inputs, slots, grammar, buffer,
                carry, parallel, stream_carry, arrive, active, cur_live, pool_carry, rem_carry, ac=None, reading=None):
        """Choose on the incoming STM. Descent commits the next attention."""
        import GraphPump
        import WffCompiler
        s = walk._walk_state
        field = ascent[0]
        eligible = cur_live & ~state.accepted & active[:, None]
        if walk.supplied is not None:
            eligible = eligible & (s.word_slots == walk._supplied(state)[:, None])
        peak = s.owner.select_concept(field, ascent[6], ascent[5], eligible,
                                      located=s.bank.native_width is not None)
        if s.bank.image_offset is not None and peak.where is None:
            position = peak.place.clamp_min(0)
            peak = peak._replace(where=field.wires[s.stream, position])
        snapshot_tree = WffCompiler.view(grammar[2][0], carry.compilation.cache) if carry.compilation is not None else grammar[2][0]
        step = incoming.turn.expand_as(active) if stream_carry is None else stream_carry[-1]
        leaf = GraphPump.propose(walk, ascent, peak, snapshot_tree, arrive[0],
                                 GraphPump.pump_time(walk.model, step))
        if reading is None:
            reading = self.examine(walk, inputs, carry)
        scheduled = walk._choose_round(state, incoming, reading, snapshot_tree, slots, grammar,
            buffer, pool_carry=pool_carry, rem_carry=rem_carry, cur_live=cur_live,
            concept_ready=(peak.row >= 0) & (step > 0), leaf=leaf,
            intake_ready=step > 0, ac=ac)
        return SummitDecision(eligible, peak, snapshot_tree, step, leaf, scheduled)
