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


class RegisteredRound(NamedTuple):
    """Fixed-width issue tag and write reservations, one row per physical lane."""
    lane: torch.Tensor
    episode: torch.Tensor
    tick: torch.Tensor
    sensory: torch.Tensor
    cognition: torch.Tensor
    action: torch.Tensor

    @classmethod
    def issue(cls, scheduled, episode):
        rounds, _, _, look, rule, push, tree, _, reverse, _, stroke = scheduled
        lane = torch.arange(len(look), device=look.device)
        return cls(lane, episode, (rounds.turn - 1).expand_as(lane), look,
                   push | (rule >= 0) | (tree >= 0) | (reverse >= 0), stroke)

    def current(self, episode, turn):
        lane = torch.arange(len(episode), device=episode.device)
        return (self.lane == lane) & (self.episode == episode) & (self.tick == turn - 1)

    def retire(self, scheduled, episode, unit):
        """Validate once at execution. Empty producers retire as failed enqueue."""
        rounds, left, kind, look, rule, push, tree, penalty, reverse, _, stroke = scheduled[:11]
        valid = self.current(episode, rounds.turn)
        missing = valid & push & (unit < 0)
        index = (rounds.turn - 1).reshape(1)
        failed = rounds.stages.failed
        off = torch.zeros_like(missing)
        update = failed.index_select(0, index) | torch.stack((off, missing, off), -1)[None]
        stages = rounds.stages._replace(failed=failed.index_copy(0, index, update))
        return (rounds._replace(stages=stages), left & valid, kind, look & valid,
                torch.where(valid, rule, -1), valid & push & ~missing, torch.where(valid, tree, -1),
                torch.where(valid, penalty.long() + missing.long(), 0), torch.where(valid, reverse, -1),
                stroke & valid)

    def conflicts(self, motor, col, pushes):
        # A tree op can change the pending unit, and a look can fill it.
        busy = self.cognition[:, None] | (self.sensory[:, None] & col.ne(pushes))
        return torch.where(motor, self.action[:, None] & col.ne(1), busy)


def stage_choices(scores, legal, idle, pending, available, opened, push_open,
                  looks, pushes, trees, reverses, act, temperature, imagine=None, reserved=None, synchronous=False, single_pump=False, cost_critic=False, parallel=False, parallel_close=None, *, replay_action=None):
    """Arbitrate the latches before running any stage. Done cancels work.
    Reserve the departing unit even if the new look produces no replacement.
    An addressed image owns only its source record and can coexist with a look.
    """
    width = scores.size(-1)
    col = torch.arange(width, device=scores.device)
    percept = (col == 0) | ((col >= 2) & (col < looks))
    motor = (col == 1) | (col == act)
    # Rows whose supplied action is a stroke, where the motor is a drive
    # beside the grammar and no column of its draw.
    spoken = None

    def draw(mask, i, enabled):
        valid = legal & mask & enabled[:, None]
        idle_score = idle[:, i:i+1].to(scores)
        if i == 2:
            idle_score = idle_score.masked_fill(~opened[:, None], -torch.inf)
        logits = torch.cat((scores.masked_fill(~valid, -torch.inf), idle_score), -1).float()
        sampling = logits
        if temperature > 0:
            sampling = logits / temperature
            noise = torch.empty_like(sampling).exponential_().clamp_min(torch.finfo(sampling.dtype).tiny).log()
            action = (sampling - noise).argmax(-1)
        else:
            action = logits.argmax(-1)
        if i == 1 and replay_action is not None:
            supplied = enabled & (replay_action >= 0) & (replay_action < width)
            action = torch.where(supplied, replay_action, action)
            if spoken is not None:
                # The grammar rests while the supplied stroke is made.
                action = torch.where(spoken, width, action)
        def selected(x):
            return x.softmax(-1).gather(1, action[:, None])[:, 0]
        prob = selected(logits)
        proposal = (selected(sampling.detach()).clamp_min(torch.finfo(logits.dtype).tiny).reciprocal()
                    if temperature > 0 else torch.zeros_like(prob))
        if i == 1 and replay_action is not None:
            # A supplied choice was not drawn and has no chance to correct for.
            proposal = torch.where(supplied, 0., proposal)
        return action, logits, prob, proposal

    if synchronous:
        # Only grammar (including done and idle) is sampled. Reuse the
        # existing look and motor columns as continuous field drives.
        can_emit = act < width
        drive = scores[:, act] if can_emit else torch.zeros_like(scores[:, 0])
        rest = idle[:, 2]
        gain = (drive - rest).clamp(0, 1)
        admissible = opened if single_pump else opened & ~available & ~pending
        strokes = admissible & legal[:, min(act, width-1)] & can_emit
        gain = torch.where(strokes, gain, 0.)
        if replay_action is not None and can_emit:
            # A supplied stroke is made whole. The draw below has no column
            # for it: without this it would end as a grammar action that
            # nothing executes.
            spoken = strokes & replay_action.eq(act)
            gain = torch.where(spoken, 1., gain)
        grammar = ~percept & (col != act)
        if single_pump:
            # Sensory activation is automatic. The legacy look and fragment
            # columns carry no command, score, or veto in this schedule.
            legal = legal & ~percept
            if parallel:
                grammar = grammar & (col != pushes)
                # A forest must still be reduced after intake drains.
                if torch.is_tensor(parallel_close):
                    legal = legal & ((col != 1) | parallel_close[:, None])
                legal = legal & ((col != 1) | ~available[:, None])
            required = opened & ~(gain > 0)
            if parallel:
                # Independent intake can be the only work this round.
                required = required & ~available & (legal & grammar).any(-1)
            hold = idle[:, 1] if cost_critic else torch.maximum(idle[:, 1], drive)
            hold = hold.masked_fill(required, -torch.inf)
            exhausted = required & ~(legal & grammar).any(-1)
            legal = legal | (exhausted[:, None] & (col == 1))
        else:
            hold = torch.maximum(idle[:, 1], torch.where(available & ~pending, scores[:, 0], rest))
            hold = torch.where(admissible & can_emit, torch.maximum(hold, drive), hold)
        idle = torch.stack((idle[:, 0], hold, rest), -1)
        c = draw(grammar, 1, opened)
        action, logits, prob, proposal = c
        done = action.eq(1) | ~opened
        push = action.eq(pushes) & (trees > pushes)
        if parallel and trees > pushes:
            # Use the same exploration temperature as the grammatical draw.
            # A deterministic sign gate during training can permanently starve
            # a lane after intake receives its first positive cost.
            margin = scores[:, pushes] - idle[:, 0]
            if temperature > 0:
                noise = torch.empty_like(margin).uniform_()
                margin = margin + temperature * torch.logit(noise, eps=torch.finfo(noise.dtype).eps)
            push = opened & ~done & push_open & legal[:, pushes] & (margin >= 0)
        read = torch.zeros_like(done) if single_pump else ~done & available & (~pending | (push & push_open))
        gain = torch.where(done, 0., gain)
        silent = torch.full_like(action, width)
        actions = torch.stack((torch.where(push, pushes, silent) if parallel else torch.where(read, 0, silent), action,
                               torch.where(done, 1, torch.where(gain > 0, act, silent))), 1)
        def report(mask, quiet):
            return torch.cat((scores.masked_fill(~mask, -torch.inf), quiet[:, None]), -1).float()
        intake = ((col == pushes) & legal) if parallel else (col == 0) & (not single_pump)
        heads = torch.stack((report(intake, idle[:, 0]), logits, report(motor, rest)), 1)
        one, zero = torch.ones_like(prob), torch.zeros_like(prob)
        stages = StageHistory(actions, heads, torch.stack((one, prob, one), 1),
                              torch.stack((zero, proposal, zero), 1), torch.zeros_like(actions, dtype=torch.bool))
        return dict(stages=stages, action=action, look=read, looks=read, replay=replay_action,
                    fragment=torch.full_like(action, -1), push=push, stroke=gain > 0,
                    motor_gain=gain, tree=torch.where((action >= trees) & (action < reverses), action-trees, -1),
                    reverse=torch.where((action >= reverses) & (action < width), action-reverses, -1),
                    rule=torch.where((action >= looks) & (action < pushes), action-looks, -1),
                    eligible=torch.isfinite(logits).sum(-1) > 1, probability=prob, proposal=proposal,
                    logits=scores.masked_fill(~legal, -torch.inf), scores=scores)

    if reserved is not None:
        # Only enqueue can depend on the in-flight receipt. Check it on arrival.
        # A blocked head can still idle. Done always drains.
        legal = legal & ~reserved.conflicts(motor, col, pushes)
    m = draw(motor, 2, torch.ones_like(opened))
    live = opened & m[0].ne(1)
    c = draw(~(motor | percept), 1, live)
    push = c[0].eq(pushes) & (trees > pushes)
    release = push & push_open
    field_busy = (c[0] >= trees) & (c[0] < reverses)
    if imagine is not None:
        field_busy = field_busy & c[0].ne(trees + imagine)
    p = draw(percept, 0, live & available & ~field_busy & (~pending | release))
    actions, logits, prob, proposal = (torch.stack(cols, 1) for cols in zip(p, c, m))
    stages = StageHistory(actions, logits, prob, proposal, torch.zeros_like(actions, dtype=torch.bool))
    # A single diagnostic action for serial consumers. Execution and credit
    # use the independent choices, including a simultaneous stroke.
    primary = torch.where(m[0] != width, 2, torch.where(c[0] != width, 1, 0))
    def pick(column):
        return column.gather(1, primary[:, None])[:, 0]
    return dict(stages=stages, action=pick(actions), look=p[0].eq(0), looks=p[0].ne(width),
                fragment=torch.where((p[0] >= 2) & (p[0] < looks), p[0]-2, -1),
                push=push, stroke=m[0].eq(act),
                tree=torch.where((c[0] >= trees) & (c[0] < reverses), c[0]-trees, -1),
                reverse=torch.where((c[0] >= reverses) & (c[0] < width), c[0]-reverses, -1),
                rule=torch.where((c[0] >= looks) & (c[0] < pushes), c[0]-looks, -1),
                eligible=(torch.isfinite(logits).sum(-1) > 1).any(-1),
                probability=pick(prob), proposal=pick(proposal),
                logits=scores.masked_fill(~legal, -torch.inf), scores=scores)


class ComposeRounds(NamedTuple):
    """Operator history and the streams that have already taken done."""
    turn: torch.Tensor
    closed: torch.Tensor
    history: RoundHistory
    #: Proprioception's rows ``[B, Proprioception.SEATS]`` as the round's
    #: operator finds them: the record of the last round and, on the last
    #: rows (``AttentionNetwork.own`` of them), Attention's own percepts as
    #: it last wrote them. Silent before a row's first round.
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
            if tree_open is not None and options['pipeline'][2] >= 0:
                stroke = stroke & tree_open[:, options['pipeline'][2]]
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
