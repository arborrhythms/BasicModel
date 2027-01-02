"""Credit for articulating a perceived word and its grounded percepts."""

import math
from typing import NamedTuple

import torch
from torch.nn import functional as F


# The readout starts near indifference. Express the two learned gains in
# units of the small motor updates, independently of vocabulary size.
SELECTION_SCALE = 5e-4
# The spread of an untaught drive: up to a tenth of one such update. A
# full update's worth turns the untaught menu toward reading letter by
# letter; this much paints a stroke and leaves the menu as it was.
DRIVE_START = .1 * SELECTION_SCALE


def painted_labels(table, index, painted, words):
    """Match each painted percept to the target at its own output position.

    The canvas reserves the dominant spelling's width even for an attempted
    silent stroke. Targets enter only this post-response learning boundary.
    """
    ids, activity = painted[:2]
    slots = index[ids.clamp_min(0)]
    spelling = table[slots.clamp_min(0)]
    lengths = (spelling >= 0).sum(-1) * (slots >= 0) * (ids >= 0)
    winner = activity.masked_fill(ids < 0, -1).argmax(-1, keepdim=True)
    widths = lengths.gather(-1, winner).squeeze(-1)
    starts = widths.cumsum(-1) - widths
    targets = [([-2] * int(getattr(word, 'place', 0)) + list(word.encode('utf8')))
               if word else [] for word in words]
    extent = max(1, max(map(len, targets), default=0))
    wanted = table.new_tensor([row + [-2] * (extent - len(row)) for row in targets])
    positions = starts[..., None, None] + torch.arange(table.size(1), device=table.device)
    positions = positions.expand_as(spelling)
    expected = wanted.gather(1, positions.clamp_max(extent - 1).flatten(1)).reshape_as(spelling)
    matched = ((spelling < 0) | ((positions < extent) & (spelling == expected))).all(-1)
    return matched & (lengths > 0)


class Articulation(NamedTuple):
    """One sentence's fixed addresses and learned lexical response logits.

    An individual symbol supplies a direct gain and can facilitate or
    inhibit other symbols. The menu sees bounded evidence. The output
    objective alone fits the gains, including when no act was sampled.
    """
    symbols: torch.Tensor
    percepts: torch.Tensor
    scores: torch.Tensor
    live: torch.Tensor
    sensory: torch.Tensor
    seats: torch.Tensor | None = None
    values: torch.Tensor | None = None

    regions: torch.Tensor | None = None

    def bind(self, points):
        return self._replace(values=points[self.percepts[..., 0].clamp_min(0)])

    def with_reading(self, accepted):
        return self._replace(live=self.live & (accepted | self.sensory))

    def focused(self, tree, code, frontier=None):
        """Find the admitted motor form of the focused STM occurrence.

        A bound lexical command applies only to its own complete occurrence.
        Other points, including unlocated concepts, retain their whole code.
        """
        from Memory import ParseFrontier as C
        slot = C.at(tree)
        if self.regions is None:
            match = (self.values == code[:, None]).all(-1)
        else:
            region = C.gather(tree[C.REGION], slot.clamp_min(0))
            point = (C.gather(tree[C.BUFFER], slot.clamp_min(0)) if frontier is None
                     else frontier.read(tree, slot.clamp_min(0))[0])
            bound = (point == code).all(-1)
            match = bound[:, None] & (self.regions == region[:, None]).all(-1) & (region[:, 1:] > region[:, :1])
        return match & self.live & (slot >= 0)[:, None]

    def pressure(self, painted):
        # A realized stroke spends evidence for its own addresses only.
        # An unrelated stroke cannot exhaust a different candidate.
        addresses, amounts = painted[:2]
        overlap = (addresses[:, None] == self.values[:, :, None]).all(-1, keepdim=True)
        used = (overlap * amounts[:, None].detach()).flatten(2).amax(-1)
        score = self.scores.detach().tanh()
        # Compare the stroke with its own drive. A weak but complete
        # stroke otherwise keeps winning until it paints the whole canvas.
        spent = torch.minimum(used, score.relu())
        return torch.where(self.live, score - 2 * spent, -torch.inf)

    def menu(self, chooser, menu, painted, left, pending):
        drive = self.pressure(painted).amax(-1)
        drive = torch.where(self.live.any(-1), drive, 0.)
        ready = torch.where(left | pending, drive.abs(), drive.relu())
        attend = ready * left * ~pending
        push = ready * pending
        emit = ready * ~left * ~pending
        # A word ready to be pushed or said holds the round open: ``done``
        # cancels the round's work, and on a neutral menu it would otherwise
        # tie with resting (as in :meth:`Temporal.menu`).
        rest = (-drive).relu() * ~left * ~pending - push - emit
        # A log-odds adjustment in units of the uniform menu's surprisal.
        # The chooser still applies legality, samples, and can take another
        # operator. No availability bit, action or replay history is changed.
        columns = torch.cat((chooser._look_menu_columns[:2], chooser._tree_menu_columns[:1]))
        delta = torch.stack((attend, rest, emit), -1).to(menu)
        return menu.index_add(1, columns, delta * (2 * math.log(menu.shape[1])))

    def activity(self, broad):
        # Transpose only the originating columns. A competing, generalized
        # inverse may have arbitrary magnitude on an underdetermined system.
        score = self.scores.detach().tanh().relu() * self.live
        strength = score[..., None].expand_as(self.percepts)
        address = self.percepts.flatten(1)
        support = broad.T.new_zeros(broad.T.shape).scatter_reduce(
            1, address.clamp_min(0), strength.flatten(1).to(broad) * (address >= 0), 'amax')
        confidence = support.amax(1, keepdim=True)
        return (support + broad.T * (1 - confidence) /
                (1 + confidence * broad.T.detach().amax(1, keepdim=True))).T

    def loss(self, model, *, painted=None, active=None):
        if active is not None:
            self = self._replace(live=self.live & active[:, None])
        # Only grade recognized outputs after the response has been fixed.
        owner = model._concept_owner()
        answers = [model.inputSpace.data.what(q) for q in model._sentence_answer_questions]
        wanted = []
        for answer in answers:
            text = answer.what
            if not answer.available or not isinstance(text, str):
                wanted.append(-2)
            elif not text:
                wanted.append(-1)  # Explicit silence supplies negative credit.
            else:
                word = owner.interpret.word_for_form(text)
                wanted.append(-2 if word is None else word)
        labels = self.symbols.new_tensor(wanted)
        positive = self.symbols == labels[:, None]
        mask = self.live & ((positive & self.live).any(-1) | labels.eq(-1))[:, None]
        if self.seats is not None and getattr(model, 'no_backprop', False) and model.training:
            weight = model.outputSpace.motor_network.selection
            err = (positive.float() - self.scores.sigmoid()) * mask
            peers = (self.live.sum(1, keepdim=True) - 1).clamp_min(1)
            context = (err.sum(1, keepdim=True) - err) * self.live / peers
            change = torch.stack((err, context), -1).flatten(0, 1)
            model._inverse_session.answer(weight, torch.zeros_like(weight).index_add(
                0, self.seats.flatten(), change.to(weight)))
        loss = F.binary_cross_entropy_with_logits(self.scores.float(), positive.float(), reduction='none')
        return (loss * mask).sum(-1) / mask.sum(-1).clamp_min(1)


def opening(model, concepts, live):
    """Project admitted lexical symbols onto their unique originating rows.

    An unambiguous reciprocal definition shares those motor coordinates with
    the named value. No definition is created here. Ambiguous identities and
    unseen words continue to use the ordinary broad inverse.
    """
    owner, motor = model._concept_owner(), model.outputSpace.motor_network
    # Invert brought once, excluding seats with multiple explanations.
    origins = {}
    for atom, seat in owner._concept_allocator.brought.items():
        origins[seat] = atom if seat not in origins else None
    from PerceptCollections import things
    table = []
    for word in sorted(owner._word_definition_ids()):
        seat = owner.symbol_seat(word)
        atom = origins.get(seat)
        if atom is None or seat >= motor.rows:
            continue
        objects = owner.definitions.objects(word)
        value = -1
        if len(objects) == 1 and len(owner.definitions.words(objects[0])) == 1:
            peer = origins.get(owner.symbol_seat(objects[0]))
            if peer is not None and owner.basic_percepts.is_value(peer):
                value = peer
        table.append((word, seat, atom, value))
    if not table:
        return None
    catalog = concepts.new_tensor(table)
    labels = catalog[:, 0].contiguous()
    ids = concepts.masked_fill(~live, -1)
    where = torch.searchsorted(labels, ids.contiguous()).clamp_max(len(table) - 1)
    valid = labels[where] == ids
    sensory = torch.zeros_like(valid)
    if getattr(model, '_opening_things', None):
        # Read the admitted percept of each of the row's things, in the
        # order of their places: the row's answer names them one after
        # another, however many there are. No grader or raw pixel value is
        # available to the motor network.
        seen = torch.full_like(ids, -1)
        for b in range(len(ids)):
            found = sorted(things(model, b), key=lambda thing: thing['where'])[:ids.shape[1]]
            if found:
                seen[b, :len(found)] = ids.new_tensor([thing['percept'] for thing in found])
        match = (seen[..., None] == catalog[:, 3]) & (seen[..., None] >= 0)
        sensory = match.any(-1) & ~live.any(-1, keepdim=True)
        where = torch.where(sensory, match.long().argmax(-1), where)
        valid = valid | sensory
    selected = catalog[where]
    direct, context = motor.selection[selected[..., 1]].unbind(-1)
    context = context * valid
    peers = (valid.sum(-1, keepdim=True) - 1).clamp_min(1)
    scores = direct + (context.sum(-1, keepdim=True) - context) / peers
    return Articulation(selected[..., 0], selected[..., 2:], scores / SELECTION_SCALE, valid, sensory, selected[..., 1])


class Temporal(NamedTuple):
    """Two motor candidates from the current and unit-delayed percept fields.

    The projection is tied across identities. Context is population size,
    presence of a prior observation and change in the active support.
    The empty projection leaves the ordinary motor inverse unchanged.
    """
    percepts: torch.Tensor
    scores: torch.Tensor
    live: torch.Tensor
    lexical: Articulation | None = None
    context: torch.Tensor | None = None
    #: ``[B]``: some word of the sentence, read or not, is a learned answer.
    wanted: torch.Tensor | None = None
    #: ``[capacity]``: the bytes each percept spells.
    widths: torch.Tensor | None = None
    points: torch.Tensor | None = None
    values: torch.Tensor | None = None

    strengths: torch.Tensor | None = None

    def bind(self, points, response=None):
        # Bind learned pressure together with each opaque candidate at
        # opening. No percept addresses travel in the descent command.
        lexical = None if self.lexical is None else self.lexical.bind(points)
        ids = self.percepts.squeeze(-1)
        strengths = None if response is None else response(ids).clamp(0., 1.)
        return self._replace(points=points, lexical=lexical, values=points[ids.clamp_min(0)],
                             strengths=strengths)

    @classmethod
    def project(cls, weights, current, previous, rows, live, containment=None):
        support = torch.stack((current, previous), 1)
        # Inhibit a part only by its own active wholes. Neither the source
        # projection nor motor expression ranks identities by string length.
        if containment is not None:
            wholes, parts, capacity = containment
            covered = support.new_zeros(*support.shape[:2], capacity)
            covered.scatter_reduce_(2, parts.expand(*support.shape[:2], -1),
                                    support.index_select(2, wholes), 'amax')
            support = (support - covered.index_select(2, rows)).relu()
        mass, at = support.max(-1)
        valid = (mass > 0) & live.any(-1, keepdim=True)
        changed = ((current > 0) != (previous > 0)).any(-1)
        context = (live.sum(-1) > 1).long() * 4 + valid[:, 1].long() * 2 + changed.long()
        # A changed observation can still contain the previous form (a
        # near match). Distinguish that from an unrelated question without
        # inspecting its text or desired answer. The learned policy decides
        # whether either context speaks or stays silent.
        overlaps = (current.gather(1, at[:, 1:2]).squeeze(1) > 0) & valid[:, 1]
        context = context + 8 * overlaps.long()
        scores = weights[context] / SELECTION_SCALE
        return cls(rows[at].masked_fill(~valid, -1).unsqueeze(-1), scores, valid, context=context)

    def with_reading(self, accepted):
        lexical = None if self.lexical is None else self.lexical.with_reading(accepted)
        return self._replace(live=self.live & accepted.any(-1, keepdim=True), lexical=lexical)

    def current_drive(self):
        """Keep the established source until a stronger present drive displaces it.

        The command menu and the motor must agree on which source is
        being serviced. Equal drives retain the unit-delayed percept.
        """
        now, prior = self.scores.detach().unbind(1)
        return self.live[:, 0] & (now > 0) & (~self.live[:, 1] | (now > prior))

    def illuminate(self, span, activity, last=None):
        """When reading the present source, attend its next unread start.

        Every overlapping extent beginning there competes in the graph.
        Coverage advances only on commit. A delayed or silent source
        leaves the whole sensory field available.
        """
        start, end = span.unbind(-1)
        unread = (activity > 0) & (end > start)
        if last is not None:
            ahead = unread & (start >= last[:, 1:])
            unread = torch.where(ahead.any(1, keepdim=True), ahead, unread)
        first = torch.where(unread, start, end.amax(1, keepdim=True)).amin(1, keepdim=True)
        return torch.where(self.current_drive()[:, None] & (start != first), 0., activity)

    def declined(self):
        """The words read ``[B, W]`` whose learned choice is to stay unsaid in
        a sentence that holds a word to say."""
        words = self.lexical
        return words.live & ~words.sensory & (words.scores.detach() < 0) & self.wanted[:, None]

    def holds_declined(self, tree, declined):
        """Whether the leaf ``act`` would say ``[B]`` is such a word. The leaf
        may hold companion percepts beside the word's own."""
        from Memory import ParseFrontier as C
        slot = C.at(tree)
        at = slot.clamp_min(0)
        from MotorCortex import motor_root
        code = motor_root(tree, at)
        match = self.lexical.focused(tree, code)
        return (match & declined).any(-1) & ~(match & self.lexical.live & ~declined).any(-1)

    def end(self, canvas):
        """The byte after the strokes painted ``[B]``: an answer is written on
        its own canvas, whatever the places of its words in the input."""
        from MotorCortex import match_points
        rows = match_points(canvas[0], self.points)
        occupied = canvas[1].squeeze(-1) > 0
        return torch.where(occupied, self.widths[rows], 0).sum(1)

    def from_tree(self, tree):
        """Arbitrate the whole accepted STM point and the delayed motor command."""
        from Memory import ParseFrontier as C
        ready = C.at(tree) >= 0
        # Coincident sources must not paint the entire prior stimulus over
        # every current constituent. Arbitrate the two learned drives once.
        current = self.current_drive()
        now = current & ready
        # Summit issues continuous pressure independently of the legacy
        # menu. Respect the same learned refusal at the actual stroke.
        if self.lexical is not None and self.wanted is not None:
            now = now & ~self.holds_declined(tree, self.declined())
        valid = torch.stack((now, self.live[:, 1] & ~current), -1)
        return self._replace(live=valid)

    def activity(self, broad):
        if self.lexical is not None:
            broad = self.lexical.activity(broad)
        return Articulation.activity(self, broad)

    def menu(self, chooser, menu, painted, left, pending, *, pushes, available, tree=None, independent=False):
        mute = torch.zeros_like(available)
        if self.lexical is not None:
            menu = self.lexical.menu(chooser, menu, painted, left, pending)
            if self.wanted is not None and tree is not None:
                # ``act`` is chosen at each round for the word held there. A
                # declined word is passed over and leaves nothing to say.
                declined = self.declined()
                mute = self.holds_declined(tree, declined)
                pushes = pushes - declined.long().sum(-1)
        evidence = self.scores.detach().tanh().masked_fill(~self.live, -1.)
        drive = torch.where(self.live.any(-1), evidence.amax(-1), 0.)
        # A synchronous motor can retire the preceding STM leaf while
        # attention acquires another one. The delayed field needs one cue.
        current = self.current_drive()
        backlog = pushes > painted[3]
        seek = (pushes == 0) | (current & available)
        speak = backlog & ~mute & (current | (painted[3] == 0))
        strength = drive.relu()
        stop = torch.where(seek | speak, (-drive).relu(), drive.abs())
        acquire = strength * seek
        emit = strength * speak
        if independent:
            # Read and write have distinct idle thresholds. A busy motor
            # must neither issue nor suppress a sensory acquisition.
            delta = torch.stack((stop - torch.maximum(acquire, emit),
                                 torch.where(speak, drive, -strength)), -1)
        else:
            delta = torch.stack((stop - acquire - emit,
                                 emit - torch.maximum(acquire * ~speak, strength * mute) - stop), -1)
        columns = torch.cat((chooser._look_menu_columns[1:2], chooser._tree_menu_columns[:1]))
        return menu.index_add(1, columns, delta.to(menu) * (2 * math.log(menu.size(1))))

    def credit(self, positive, silence):
        supported = (positive & self.live).any(-1) | silence
        mask = self.live & supported[:, None]
        loss = F.binary_cross_entropy_with_logits(self.scores.float(), positive.float(), reduction='none')
        return (loss * mask).sum(-1) / mask.sum(-1).clamp_min(1)

    def loss(self, model, *, painted=None, active=None):
        if active is not None:
            self = self._replace(live=self.live & active[:, None])
        # Compare native addresses only after the policy has committed.
        from FieldReverse import codebook
        basic = model._concept_owner().basic_percepts
        rows, table = codebook(basic)
        answers = [model.inputSpace.data.what(q) for q in model._sentence_answer_questions]
        words = [a.what if a.available and isinstance(a.what, str) else None for a in answers]
        width = table.size(1)
        targets = [list(w.encode('utf-8')) if w else [] for w in words]
        wanted = table.new_tensor([t + [-1] * (width - len(t)) if 0 < len(t) <= width
                                   else [-2] * width for t in targets])
        index = table.new_full((basic.capacity,), -1)
        index[table.new_tensor(rows)] = torch.arange(len(rows), device=table.device)
        slots = index[self.percepts.squeeze(-1).clamp_min(0)]
        positive = (slots >= 0) & (table[slots.clamp_min(0)] == wanted[:, None]).all(-1)
        silence = self.live.new_tensor([w == '' for w in words])
        motor = model.outputSpace.motor_network
        local = getattr(model, 'no_backprop', False) and model.training
        session = model._inverse_session if local else None
        # Only alternatives teach the temporal selector. With one source
        # the target describes that percept's output, regardless of polarity.
        competing = self.live.sum(-1) > 1
        supported = (positive & self.live).any(-1) | silence
        if self.context is not None and local:
            weight = motor.temporal_selection
            mask = self.live & (supported & competing)[:, None]
            err = (positive.float() - self.scores.sigmoid()) * mask
            session.answer(weight, torch.zeros_like(weight).index_add(0, self.context, err.to(weight)))
        # The held root may use a different percept from the opening (for
        # example after a new admission). Credit the actual canvas identities
        # even when their activity is zero. Keep opening credit on an empty
        # canvas so an unissued response can still learn.
        ids, labels, valid = self.percepts.squeeze(-1), positive, self.live
        if painted is not None:
            if self.points is not None:
                from MotorCortex import match_points
                rows = match_points(painted[0], self.points)
                occupied = painted[1].squeeze(-1) > 0
                painted = (rows.masked_fill(~occupied, -1)[..., None], painted[1])
            written = painted[0].flatten(1)
            occupied = written >= 0
            valid = torch.cat((valid & ~occupied.any(1, keepdim=True), occupied), 1)
            ids = torch.cat((ids, written), 1)
            matches = painted_labels(table, index, painted, words).flatten(1)
            labels = torch.cat((labels, matches), 1)
        # A sentence assembled from several percepts has no whole-answer
        # candidate in the temporal menu. Its actual component strokes still
        # teach the writer, including a silent space at a requested position.
        fragmented = (labels & valid).any(-1) & ~(positive & self.live).any(-1)
        known = (labels & valid).any(-1) | silence
        response = motor.response.loss(ids, labels,
            valid & (known & (~competing | fragmented))[:, None], session)
        loss = torch.where(competing & ~fragmented, self.credit(positive, silence), response)
        return loss if self.lexical is None else loss + self.lexical.loss(model, active=active)


def temporal(model, live, lexical):
    from FieldReverse import _spelling_inventory
    owner = model._concept_owner()
    weights = model.outputSpace.motor_network.temporal_selection
    now, prior = owner._percept_delay_current, owner._percept_delay_previous
    if weights is None or now is None or prior is None or now.size(1) != len(live):
        return lexical
    basic = owner.basic_percepts
    rows, table, pull = _spelling_inventory(basic)
    if not rows:
        return lexical
    ids = table.new_tensor(rows)
    def read(values):
        return values.index_select(0, ids).amax(-1).T
    widths = table.new_zeros(basic.capacity).index_copy(0, ids, (table >= 0).sum(-1))
    # Every word of the sentence is perceived before the first is read.
    wanted = (None if lexical is None else
              (lexical.scores.detach().masked_fill(~lexical.live | lexical.sensory, -1.) > 0).any(-1))
    return Temporal.project(weights, read(now), read(prior), ids, live, (*pull, len(now)))._replace(
        lexical=lexical, wanted=wanted, widths=widths)


class PackedTemporal(NamedTuple):
    """Per-sentence projections selected by the native ring's lane cursor."""
    projections: tuple
    lexical: Articulation | None
    lives: torch.Tensor
    frames: torch.Tensor
    priors: torch.Tensor

    def bind(self, points, response=None):
        lexical = None if self.lexical is None else self.lexical.bind(points)
        return self._replace(projections=tuple(p.bind(points, response) for p in self.projections), lexical=lexical)

    def keep(self, owner, completed):
        keep_packed_percepts(owner, completed, self.frames, self.priors)

    def at(self, index):
        lane = torch.arange(len(index), device=index.device)
        def take(name):
            return torch.stack([getattr(item, name) for item in self.projections], 1)[lane, index]
        lexical = self.lexical
        if lexical is not None:
            lexical = lexical._replace(live=lexical.live & self.lives[lane, index])
        wanted = (None if lexical is None else
                  (lexical.scores.detach().masked_fill(~lexical.live | lexical.sensory, -1.) > 0).any(-1))
        return Temporal(take('percepts'), take('scores'), take('live'), lexical,
                        take('context'), wanted, self.projections[0].widths, self.projections[0].points,
                        take('values') if self.projections[0].values is not None else None,
                        take('strengths') if self.projections[0].strengths is not None else None)


def keep_packed_percepts(owner, completed, frames, priors):
    """Publish the last consumed opening, never the concatenated page."""
    lane = torch.arange(len(completed), device=completed.device)
    last = (completed - 1).clamp_min(0)
    current = frames[lane, last].transpose(0, 1)
    previous = priors[lane, last].transpose(0, 1)
    with torch.no_grad():
        owner._percept_delay_current.copy_(torch.where(
            (completed > 0)[None, :, None], current, owner._percept_delay_current))
        owner._percept_delay_previous.copy_(torch.where(
            (completed > 0)[None, :, None], previous, owner._percept_delay_previous))

def packed_percepts(owner, bank, live, own, scope, plan):
    """Read each turn once, cutting the unit delay at document boundaries."""
    from StreamBrick import stream_active_live, stream_active_own
    basic = owner.basic_percepts
    previous_dense = owner._percept_delay_previous
    slots = torch.arange(live.size(1), device=live.device)[None]
    lives, frames, priors = [], [], []
    for slot in range(plan.max_packed):
        index = torch.full((len(live),), slot, device=live.device, dtype=torch.long)
        active = stream_active_live(live, slots, plan, index)
        present = owner.basic_percepts.read_bank(bank, stream_active_own(own, scope, active))
        values = present.values.amax(2)
        dense = values.new_zeros(basic.capacity, len(live), 2).index_copy(0, bank.row_ids, values)
        frames.append(dense.transpose(0, 1))
        if slot and plan.document_end is not None:
            previous_dense = previous_dense * ~plan.document_end[None, :, slot - 1, None]
        priors.append(previous_dense.transpose(0, 1))
        lives.append(active)
        previous_dense = dense
    return torch.stack(lives, 1), torch.stack(frames, 1), torch.stack(priors, 1)


def packed_temporal(model, bank, live, own, scope, plan, lexical):
    """Project each ring sentence's observed field and its immediate predecessor.

    Uses the same basic-percept reader and learned temporal selector as an
    ordinary opening. No target or requested answer enters the projection.
    """
    from FieldReverse import _spelling_inventory
    owner = model._concept_owner()
    basic = owner.basic_percepts
    rows, table, pull = _spelling_inventory(basic)
    prior = owner._percept_delay_previous
    if not rows or prior is None:
        return None
    ids = table.new_tensor(rows)
    widths = table.new_zeros(basic.capacity).index_copy(0, ids, (table >= 0).sum(-1))
    lives, frames, priors = packed_percepts(owner, bank, live, own, scope, plan)
    projections = []
    for active, frame, prior in zip(lives.unbind(1), frames.unbind(1), priors.unbind(1)):
        current = frame.index_select(1, ids).amax(-1)
        previous = prior.index_select(1, ids).amax(-1)
        item = Temporal.project(model.outputSpace.motor_network.temporal_selection,
            current, previous, ids, active, (*pull, basic.capacity))._replace(widths=widths)
        projections.append(item)
    return PackedTemporal(tuple(projections), lexical, lives, frames, priors)


class WorldDelay(NamedTuple):
    """Prior percept field per world step. Only the segment selector moves."""
    rows: torch.Tensor
    samples: torch.Tensor

    @classmethod
    def freeze(cls, priors):
        # Compact once outside the pump. Never filter by the current sign.
        rows = priors.detach().ne(0).any((0, 1, 3)).nonzero().flatten()
        return cls(rows, priors.detach().index_select(2, rows))

    def at(self, segment):
        if segment is None:
            sample = self.samples[:, 0]
        else:
            lanes = torch.arange(len(segment), device=segment.device)
            sample = self.samples[lanes, segment]
        return self.rows, sample.transpose(0, 1)
