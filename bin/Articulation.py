"""Credit for articulating a perceived word and its grounded percepts."""

import math
from typing import NamedTuple

import torch
from torch.nn import functional as F


# The readout starts at indifference. Express the two learned gains in
# units of the small motor updates, independently of vocabulary size.
SELECTION_SCALE = 5e-4
PRELEXICAL = -2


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

    def with_reading(self, accepted):
        return Articulation(self.symbols, self.percepts, self.scores,
                            self.live & (accepted | self.sensory), self.sensory)

    def pressure(self, painted):
        # A realized stroke spends evidence for its own addresses only.
        # An unrelated stroke cannot exhaust a different candidate.
        addresses, amounts = painted[:2]
        overlap = addresses[:, None] == self.percepts[..., 0, None, None]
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
        rest = (-drive).relu() * ~left * ~pending
        # A log-odds adjustment in units of the uniform menu's surprisal.
        # The chooser still applies legality, samples, and can take another
        # operator. No availability bit, action or replay history is changed.
        columns = torch.cat((chooser._look_menu_columns[:2], chooser._push_menu_column,
                             chooser._tree_menu_columns[:1]))
        delta = torch.stack((attend, rest, push, emit), -1).to(menu)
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
        # A prelexical pair has no independent lexical inverse. Preserve
        # equal strengths on its two native addresses once activated.
        paired = ((self.symbols == PRELEXICAL) & self.live).any(1, keepdim=True)
        confidence = torch.where(paired & (confidence > 0), 1., confidence)
        return (support + broad.T * (1 - confidence) /
                (1 + confidence * broad.T.detach().amax(1, keepdim=True))).T

    def loss(self, model):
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
        positive = (self.symbols == labels[:, None]) & labels[:, None].ge(0)
        basic = owner.basic_percepts
        if getattr(basic, 'form_rows', None):
            # A prelexical response is graded by its actual native form.
            for i, answer in enumerate(answers):
                if answer.available and isinstance(answer.what, str) and answer.what:
                    for row in basic.form_rows.get(answer.what.encode(), ()):
                        positive[i] |= (self.symbols[i] == PRELEXICAL) & (self.percepts[i, :, 0] == row)
        mask = self.live & ((positive & self.live).any(-1) | labels.eq(-1))[:, None]
        loss = F.binary_cross_entropy_with_logits(self.scores.float(), positive.float(), reduction='none')
        return (loss * mask).sum(-1) / mask.sum(-1).clamp_min(1)


def opening(model, concepts, live):
    """Project admitted lexical symbols onto their unique originating rows.

    An unambiguous reciprocal definition shares those motor coordinates with
    the named value. No definition is created here. Ambiguous identities and
    unseen words continue to use the ordinary broad inverse.
    """
    owner, motor = model._concept_owner(), model.motor_network
    # Invert brought once, excluding seats with multiple explanations.
    origins = {}
    for atom, seat in owner._concept_allocator.brought.items():
        origins[seat] = atom if seat not in origins else None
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
        return _paired(model, concepts, live)
    catalog = concepts.new_tensor(table)
    labels = catalog[:, 0].contiguous()
    ids = concepts.masked_fill(~live, -1)
    where = torch.searchsorted(labels, ids.contiguous()).clamp_max(len(table) - 1)
    valid = labels[where] == ids
    sensory = torch.zeros_like(valid)
    scene = getattr(model.inputSpace, '_scene_value_reading', None)
    if scene is not None and scene[0].shape == (len(ids), 1):
        # Read the admitted intensity percept. No grader or raw pixel value
        # is available to the motor network.
        match = (scene[0] == catalog[:, 3]) & (scene[0] >= 0)
        sensory = match.any(-1, keepdim=True) & ~live.any(-1, keepdim=True)
        sensory = sensory & (torch.arange(ids.shape[1], device=ids.device) == 0)
        where = torch.where(sensory, match.long().argmax(-1, keepdim=True), where)
        valid = valid | sensory
    selected = catalog[where]
    direct, context = motor.selection[selected[..., 1]].unbind(-1)
    context = context * valid
    peers = (valid.sum(-1, keepdim=True) - 1).clamp_min(1)
    scores = direct + (context.sum(-1, keepdim=True) - context) / peers
    lexical = Articulation(selected[..., 0], selected[..., 2:], scores / SELECTION_SCALE, valid, sensory)
    # Admission of an unrelated word must not disable a learned pair.
    # Keep the entire lexical path when any symbol in that lane resolved.
    pair = _paired(model, concepts, live)
    if pair is None:
        return lexical
    use = ~valid.any(1, keepdim=True) & pair.live
    return Articulation(*(torch.where(use[..., None] if a.ndim == 3 else use, a, b)
                          for a, b in zip(pair, lexical)))


def scalar_atoms(basic):
    """The scalar chart and the image alphabet have different inverses."""
    levels = set(basic.level_seats.tolist())
    return [r for r in sorted(basic.promoted_rows)
            if basic.is_value(r) and basic.occurrences[r][0][0] not in levels]


def partners(owner):
    """Return mutually supported native pairs and their reliability mask."""
    from ScalarPercepts import scalar_place
    sigma = getattr(owner, 'order_zero', None)
    if not getattr(sigma, 'n_candidates', 0):
        return None
    basic = owner.basic_percepts
    forms = sorted({row for group in getattr(basic, 'form_rows', {}).values() for row in group})
    if not forms:
        return None
    values = scalar_atoms(basic)
    place = scalar_place(owner)
    if place is not None:
        values.append(place)
    if not values:
        return None
    weights = sigma.candidate_weight.detach().clamp_min(0.)
    peak = weights.amax(1)
    def partner(rows):
        ids = torch.tensor(rows, device=weights.device)
        columns = weights.index_select(1, ids)
        strength, pick = columns.max(1)
        mutual = (columns == strength[:, None]).sum(1).eq(1)
        best = columns.amax(0)
        mutual &= strength.eq(best[pick]) & (columns == best).sum(0)[pick].eq(1)
        return ids[pick], strength, mutual
    form, f, unique_f = partner(forms)
    value, v, unique_v = partner(values)
    # Require both links above the diffuse background. Older paired
    # rows assigned half their budget to the scalar and shared the rest.
    strong = torch.minimum(v, f) >= 4 / weights.shape[1]
    concentrated = (v == peak) & (v * 4 > weights.sum(1)) & (f * 16 > v)
    reliable = unique_f & unique_v & (strong | concentrated)
    return form, value, reliable, values, place


def _paired(model, concepts, live):
    """Read a learned two-modality receptive field before lexical admission.

    Both native addresses must choose the same candidate in return. Weak
    diffuse weights and ambiguous partners cannot license articulation.
    Never create a word, percept, definition or symbol during this read.
    """
    owner = model._concept_owner()
    from ScalarPercepts import observed_atoms
    pairs = partners(owner)
    if pairs is None or not live.shape[1]:
        return None
    form, value, reliable, _, _ = pairs
    sigma = owner.order_zero
    present = observed_atoms(model)
    scalar = concepts.new_tensor([present.get(i, -1) for i in range(len(live))])
    heard = torch.zeros((len(live), len(form)), dtype=torch.bool, device=live.device)
    observation = getattr(owner, '_percept_field', None)
    if observation is not None and observation.keys:
        ids = concepts.new_tensor([k[1] for k in observation.keys])
        active = observation.values[..., 0].detach().amax(-1).T > 0
        heard = (active[:, :, None] & ids[None, :, None].eq(form)).any(1)
    sensory = ~live.any(1)
    matched = torch.where(sensory[:, None], scalar[:, None].eq(value), heard) & reliable
    match = matched.sum(1).eq(1) & (live.sum(1) <= 1)
    index = matched.long().argmax(1)
    seats = sigma.candidate_seats[index]
    scores = model.motor_network.selection[seats, 0] / SELECTION_SCALE
    slots = torch.arange(live.shape[1], device=live.device)
    valid = match[:, None] & torch.where(sensory[:, None], slots == 0, live)
    addresses = torch.stack((form[index], value[index]), -1)
    return Articulation(torch.full_like(concepts, PRELEXICAL), addresses[:, None].expand(-1, live.size(1), -1),
                        scores[:, None].expand_as(live), valid, sensory[:, None] & valid)
