"""Credit for articulating a perceived word and its grounded percepts."""

import math
from typing import NamedTuple

import torch
from torch.nn import functional as F


# The readout starts at indifference. Express the two learned gains in
# units of the small motor updates, independently of vocabulary size.
SELECTION_SCALE = 5e-4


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

    def unread(self, live, accepted):
        """An unrelated push cannot satisfy a still unread lexical drive."""
        return (live & self.live & ~self.sensory & ~accepted & self.scores.gt(0)).any(-1)

    def drive(self):
        """Compete on log odds before the bounded stroke loses their contrast.

        A single word retains its absolute pressure. Scale co-present positive
        drives by relative odds so two confident but unequal words don't both
        saturate to one. Absent seats never participate, even on an empty row.
        """
        logits = self.scores.detach().masked_fill(~self.live, 0.)
        strength = logits.tanh()
        relative = (logits - logits.amax(-1, keepdim=True)).exp()
        return torch.where(logits > 0, strength * relative, strength)

    def pressure(self, painted):
        # A realized stroke spends evidence for its own addresses only.
        # An unrelated stroke cannot exhaust a different candidate.
        addresses, amounts = painted[:2]
        overlap = addresses[:, None] == self.percepts[..., 0, None, None]
        used = (overlap * amounts[:, None].detach()).flatten(2).amax(-1)
        score = self.drive()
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
        score = self.drive().relu()
        strength = score[..., None].expand_as(self.percepts)
        address = self.percepts.flatten(1)
        support = broad.T.new_zeros(broad.T.shape).scatter_reduce(
            1, address.clamp_min(0), strength.flatten(1).to(broad) * (address >= 0), 'amax')
        confidence = support.amax(1, keepdim=True)
        return (support + broad.T * (1 - confidence) /
                (1 + confidence * broad.T.detach().amax(1, keepdim=True))).T

    def loss(self, model):
        # Only grade recognized outputs after the response has been fixed.
        owner = model._concept_owner()
        from What import PlacedText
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
        # A placed echo supervises one output location. Its neighbours
        # are separate practice words, not negative lexical examples.
        placed = [isinstance(a.what, PlacedText) for a in answers]
        if any(placed):
            mask = mask & (~labels.new_tensor(placed, dtype=torch.bool)[:, None] | positive)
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
    from ScalarPercepts import place_row, observed_atom
    place = place_row(owner)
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
            if peer is not None and (owner.basic_percepts.is_value(peer) or peer == place):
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
    scene = getattr(model.inputSpace, '_scene_value_reading', None)
    if getattr(model, '_scalar_present', None) or getattr(model, '_scalar_empty', None):
        atoms = [observed_atom(model, b) for b in range(len(ids))]
        scalar = ids.new_tensor([a if a is not None else -1 for a in atoms])[:, None]
        if scene is not None and scene[0].shape == scalar.shape:
            scalar = torch.where(scalar >= 0, scalar, scene[0])
        scene = (scalar,)
    if scene is not None and scene[0].shape == (len(ids), 1):
        # Read the admitted intensity percept. No grader or raw pixel value
        # is available to the motor network.
        match = (scene[0] == catalog[:, 3]) & (scene[0] >= 0)
        sensory = match.any(-1, keepdim=True) & ~live.any(-1, keepdim=True)
        sensory = sensory & (torch.arange(ids.shape[1], device=ids.device) == 0)
        where = torch.where(sensory, match.long().argmax(-1, keepdim=True), where)
        valid = valid | sensory
    # The current presentation of a past question is not its answer
    # source. Leave that stroke to the learned delayed motor projection.
    questions = getattr(model, '_sentence_answer_questions', ())
    if any(getattr(q, 'offset', 0) for q in questions):
        temporal = valid.new_tensor([getattr(q, 'offset', 0) != 0 for q in questions])
        valid = valid & ~temporal[:, None]
    selected = catalog[where]
    direct, context = motor.selection[selected[..., 1]].unbind(-1)
    context = context * valid
    peers = (valid.sum(-1, keepdim=True) - 1).clamp_min(1)
    scores = direct + (context.sum(-1, keepdim=True) - context) / peers
    return Articulation(selected[..., 0], selected[..., 2:], scores / SELECTION_SCALE, valid, sensory)
