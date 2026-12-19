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
                  looks, pushes, trees, reverses, act, temperature, imagine=None, reserved=None, synchronous=False, single_pump=False, cost_critic=False, *, replay_action=None):
    """Arbitrate the latches before running any stage. Done cancels work.
    Reserve the departing unit even if the new look produces no replacement.
    An addressed image owns only its source record and can coexist with a look.
    """
    width = scores.size(-1)
    col = torch.arange(width, device=scores.device)
    percept = (col == 0) | ((col >= 2) & (col < looks))
    motor = (col == 1) | (col == act)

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
        gain = torch.where(admissible & legal[:, min(act, width-1)] & can_emit, gain, 0.)
        grammar = ~percept & (col != act)
        if single_pump:
            # Sensory activation is automatic. The legacy look and fragment
            # columns carry no command, score, or veto in this schedule.
            legal = legal & ~percept
            required = opened & ~(gain > 0)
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
        read = torch.zeros_like(done) if single_pump else ~done & available & (~pending | (push & push_open))
        gain = torch.where(done, 0., gain)
        silent = torch.full_like(action, width)
        actions = torch.stack((torch.where(read, 0, silent), action,
                               torch.where(done, 1, torch.where(gain > 0, act, silent))), 1)
        def report(mask, quiet):
            return torch.cat((scores.masked_fill(~mask, -torch.inf), quiet[:, None]), -1).float()
        heads = torch.stack((report((col == 0) & (not single_pump), idle[:, 0]), logits, report(motor, rest)), 1)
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


class PrimedSymbolReader(nn.Module):
    """Free, content/relation-driven attention over a TYPED, addressable space
    (doc/specs/reading-attention.md "(B) Global attention"; orders.md §6 "Two
    kinds of `.where`").

    Where reading attention (A) is *local* (next-word, monotonic, supervised),
    global attention is *free*: it ranges over a registry of **addressable
    spaces** -- the input window, STM, LTM, and the THREE tower codebooks
    (PartSpace part-percepts / WholeSpace whole-percepts + meronomy + taxonomy /
    SymbolSpace symbols) -- each a ``[B, M, D]`` set of candidate keys
    with a per-candidate normalized ``[start, end]`` bracket. ONE distribution
    competes ACROSS all spaces (no monotonic mask -- it can land anywhere,
    including the abstract relations that have no environmental `.where`),
    emitting a **typed** ``.where`` (which space + the bracket) and a **soft-read
    content** ``Σ αₖ·keyₖ``. Pointing the ``.where`` at the codebook/LTM is
    *introspection / recall*; at the input window it is *reading / search* --
    one mechanism, the type tag says which.

    The **stochastic element** (the two-pass superposition ``temperature``,
    :meth:`BracketKeys.superposition_scale`) flattens the distribution on
    the explore pass so a downstream task error -- NOT a next-word target --
    can shape where free attention lands (it has no supervised signal to break
    symmetry by itself; orders.md §6). Gradient stops at the keys: the
    codebook/LTM rows are EMA/persistent and DETACHED upstream, so only the
    scorer readout trains (the soft-read is differentiable through ``α`` only).
    Used for thought and generation. Numeric answer heads use only their
    affine record reader (6.8 review §11.2)."""

    SPACE_INPUT = 0
    SPACE_STM = 1
    SPACE_LTM = 2
    # Address spaces. SPACE_PART / SPACE_WHOLE appear whenever their tower
    # exposes a codebook; SPACE_SYMBOL is keyed by the primed bank's concept
    # codes (a symbol has no vector of its own).
    # Address-space model: doc/Architecture.md "Addressable attention".
    SPACE_PART = 3      # PartSpace codebook
    SPACE_WHOLE = 4     # WholeSpace codebook
    SPACE_SYMBOL = 5    # the primed bank, by its concepts' codes
    _N_SPACES = 6
    _N_FEATURES = 4   # cos(concept), cos(symbol), codebook boost, space id

    def __init__(self, hidden=16):
        super().__init__()
        # A learned per-space prior (which address space to prefer a priori).
        self.space_bias = nn.Parameter(torch.zeros(self._N_SPACES))
        # The CONSUMER gate (zero-init): how much of the soft-read to inject back
        # into a thought/generation operand. At init the consume is a no-op
        # residual; the answer loss trains it (and, through the read, the bias)
        # to retrieve content that lowers the loss.
        self.consume_gate = nn.Parameter(torch.zeros(1))

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        for key in [k for k in list(state_dict) if k.startswith(prefix + 'scorer.')]:
            state_dict.pop(key)
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                      missing_keys, unexpected_keys, error_msgs)

    def consume(self, symbols, content, *, identity=True):
        """Feed the soft-read ``content`` ``[B, Dc]`` into an owned operand
        ``symbols`` (``[B, N, D]`` or ``[B, D]``) as a zero-init chart translation
        on the common leading width. The identity operand stays in the cube.

        This closes global attention's loop (reading-attention.md "(B)"): the
        answer/output loss backprops through ``symbols`` → ``content``
        (``Σ αₖ·keyₖ``) → ``α`` → the scorer (+ this gate), so retrieval that
        helps the answer is rewarded. The keys are detached upstream, so the
        codebook / LTM / percept stores receive no gradient. Returns ``symbols``
        unchanged when there is nothing to read."""
        if (content is None or not torch.is_tensor(content)
                or symbols is None or not torch.is_tensor(symbols)):
            return symbols
        d = min(int(symbols.shape[-1]), int(content.shape[-1]))
        if d == 0:
            return symbols
        add = self.consume_gate * content[..., :d].to(symbols.dtype)   # [B, d]
        if symbols.dim() == 3:
            add = add.unsqueeze(1)                                     # [B,1,d]
        out = symbols.clone()
        if identity:
            from Layers import cube_translate
            # The read is a copy: the chart saves its input for backward, and
            # a saved view then overwritten would tie the graph to itself.
            out[..., :d] = cube_translate(out[..., :d].clone(), add)
        else:
            out[..., :d] = out[..., :d] + add
        return out

    @staticmethod
    def _cos_keys(q, keys, shared):
        """Row-wise cosine of a query ``[B, Dc]`` against ``keys`` -- ``[M, Dc]``
        when ``shared`` (one store for the whole batch -- codebook / LTM; a
        matmul, NO ``[B, M, Dc]`` materialization) or ``[B, M, Dc]`` per-batch
        (input / STM). Returns ``[B, M]`` (or ``None`` when ``q`` is absent)."""
        if q is None:
            return None
        qn = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-12)      # [B, Dc]
        kn = keys / keys.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        if shared:
            return qn @ kn.t()                                     # [B, M]
        return torch.einsum('bd,bmd->bm', qn, kn)                  # [B, M]

    def forward(self, *, concept_q, symbol_q, spaces, temperature=0.0, chooser=None, work=None):
        """Score and select across the addressable ``spaces``.

        ``spaces`` is a list of dicts, each describing one address space:
          * ``id``    -- the space-type id (``SPACE_INPUT`` / ``_STM`` /
                         ``_LTM`` / ``_CODEBOOK``);
          * ``keys``  -- candidate content, DETACHED upstream: ``[M, D]`` for a
                         SHARED store (codebook / LTM -- matmul'd, never
                         broadcast to ``[B, M, D]``) or ``[B, M, D]`` per-batch
                         (input window / STM);
          * ``where`` -- ``[B, M, 2]`` or ``[M, 2]`` normalized brackets;
          * ``boosts``-- ``[M]`` per-row intent boosts (codebook only) or None;
          * ``valid`` -- ``[B, M]`` / ``[M]`` bool mask of real candidates.

        A key is scored as the whole intension it is.

        Returns ``None`` when no space has candidates, else a dict:
          ``space_id`` ``[B]``, ``where`` ``[B, 2]``, ``content`` ``[B, Dc]``
          (the soft read), ``alpha`` ``[B, Mtot]``, ``space_of`` ``[Mtot]``."""
        if not spaces:
            return None
        usable = []
        for s in spaces:
            k = s.get("keys")
            if (k is not None and torch.is_tensor(k) and k.dim() in (2, 3)
                    and int(k.shape[-2]) > 0):
                usable.append(s)
        if not usable:
            return None
        # Batch size from a per-batch space, else from the query, else 1.
        B = 1
        for s in usable:
            if s["keys"].dim() == 3:
                B = int(s["keys"].shape[0]); break
        else:
            if concept_q is not None:
                B = int(concept_q.shape[0])
            elif symbol_q is not None:
                B = int(symbol_q.shape[0])
        # Common content width (input/STM/LTM/codebook differ, e.g. 1024 vs
        # 1020) -- slice to the min so the per-space soft reads sum cleanly.
        Dc = min(int(s["keys"].shape[-1]) for s in usable)
        if concept_q is not None:
            Dc = min(Dc, int(concept_q.shape[-1]))
        if symbol_q is not None:
            Dc = min(Dc, int(symbol_q.shape[-1]))
        if Dc <= 0:
            return None
        cq = None if concept_q is None else concept_q.detach()[..., :Dc]
        sq = None if symbol_q is None else symbol_q.detach()[..., :Dc]
        dtype = usable[0]["keys"].dtype
        dev = usable[0]["keys"].device
        prepared, logit_parts, where_parts, valid_parts, space_ids = (
            [], [], [], [], [])
        for s in usable:
            keys = s["keys"].detach()[..., :Dc]
            if torch.is_grad_enabled():
                keys = keys.clone()
            shared = (keys.dim() == 2)
            M = int(keys.shape[0] if shared else keys.shape[1])
            sid = int(s["id"])
            zeros_bm = torch.zeros(B, M, dtype=dtype, device=dev)
            cos_c = self._cos_keys(cq, keys, shared)
            cos_s = self._cos_keys(sq, keys, shared)
            cos_c = zeros_bm if cos_c is None else cos_c.to(dtype)
            cos_s = zeros_bm if cos_s is None else cos_s.to(dtype)
            boosts = s.get("boosts")
            if boosts is not None and torch.is_tensor(boosts):
                bv = boosts.detach().to(device=dev, dtype=dtype)
                if bv.ndim == 1:
                    bv = bv[None].expand(B, -1)
                if bv.shape[0] != B:
                    raise ValueError('attention boosts must belong to each batch row')
                boost_feat = F.pad(bv[:, :M], (0, max(0, M-bv.shape[1])))
            else:
                boost_feat = zeros_bm
            logit = cos_c + cos_s + boost_feat + self.space_bias[sid]
            where = s.get("where")
            if where is None or not torch.is_tensor(where):
                idx = torch.arange(M, device=dev, dtype=dtype)
                where = torch.stack([idx / M, (idx + 1) / M], dim=-1)  # [M, 2]
            where = where.to(dtype)
            if where.dim() == 2:
                where = where.view(1, M, 2).expand(B, M, 2)
            valid = s.get("valid")
            if valid is None:
                valid = torch.ones(B, M, dtype=torch.bool, device=dev)
            else:
                valid = valid.to(torch.bool)
                if valid.dim() == 1:
                    valid = valid.view(1, M).expand(B, M)
            prepared.append((keys, shared, M))
            logit_parts.append(logit)
            where_parts.append(where)
            valid_parts.append(valid)
            space_ids.append(torch.full((M,), sid, dtype=torch.long, device=dev))
        logits = torch.cat(logit_parts, dim=1)               # [B, Mtot]
        where_all = torch.cat(where_parts, dim=1)            # [B, Mtot, 2]
        valid_all = torch.cat(valid_parts, dim=1)            # [B, Mtot]
        space_of = torch.cat(space_ids, dim=0)               # [Mtot]
        if work is not None:
            if len(work) != B:raise ValueError('one attention allowance is required per row')
            from QueryWork import AttentionWork
            allowed = (work.allowed() if isinstance(work, AttentionWork) else
                       torch.tensor([meter.remaining > 0 for meter in work], device=dev, dtype=torch.bool))
            valid_all=valid_all & allowed[:,None]
        # Stochastic element: scale the PREFERENCE before masking (t=0 -> sharp;
        # t=1 -> flat over the LEGAL candidates -- the explorer).
        logits = logits * BracketKeys.superposition_scale(temperature)
        masked = logits.masked_fill(~valid_all, -torch.inf)
        live=valid_all.any(-1)
        # STOP is the sole eligible choice on an empty or exhausted row.
        stop=torch.where(live, -torch.inf, 0.)[:,None]
        all_logits=torch.cat((masked,stop),-1)
        if chooser is None:
            probability=all_logits.softmax(-1)
            selected=all_logits.argmax(-1)
        else:
            selected,probability,_=chooser.select_logits(all_logits,
                structural=(True,)*all_logits.shape[-1])
        alpha = probability[:,:-1]
        # Soft read accumulated PER SPACE (so a shared store stays [M, Dc] and
        # is matmul'd, never broadcast to [B, M, Dc]).
        content = torch.zeros(B, Dc, dtype=alpha.dtype, device=dev)
        off = 0
        for keys, shared, M in prepared:
            a_s = alpha[:, off:off + M]                      # [B, M]
            if shared:
                content = content + a_s @ keys               # [B,M]@[M,Dc]
            else:
                content = content + torch.einsum('bm,bmd->bd', a_s, keys)
            off += M
        sel = selected.clamp_max(alpha.shape[-1]-1)
        from LocalLearning import local
        session = local(self)
        if session is not None and (cq is not None or sq is not None):
            query = cq if cq is not None else sq
            match = F.cosine_similarity(query, content, dim=-1)
            err = torch.where(live, match - alpha.gather(1, sel[:, None])[:, 0], 0.)
            session.q(self.space_bias, torch.zeros_like(self.space_bias).index_add(
                0, space_of[sel], err.to(self.space_bias)) / live.sum().clamp_min(1))
            session.q(self.consume_gate, (err * match).mean().reshape_as(self.consume_gate))
        space_id = torch.where(live,space_of.to(dev)[sel],-1)
        where_sel = torch.where(live[:,None],where_all[torch.arange(B, device=dev), sel],0.)
        if work is not None and isinstance(work, AttentionWork):
            work.charge_read(live)
        elif work is not None:
            for meter,read in zip(work,live.tolist(),strict=True):
                if read:meter.require('space-read')
        return {
            "space_id": space_id,
            "where": where_sel,
            "content": content,
            "alpha": alpha,
            "space_of": space_of,
        }
