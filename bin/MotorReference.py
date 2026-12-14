"""Local motor credit for pointing at active native percepts.

The weights count support for relative sources, never particular words,
addresses, or desired outputs. Only a chosen act paints the pointer.
"""
from typing import NamedTuple

import torch
from torch.nn import functional as F

QUIET, PRIOR, NOW, PART = range(4)
TEMPORAL, PROMPTED, REPEATED, EXTENDED, SINGLE, MULTIPLE = range(6)
SHAPE = (6, 4)


def distribution(counts, contexts):
    evidence = counts.index_select(0, contexts).float()
    return evidence / (1 + evidence.sum(1, keepdim=True))


@torch.no_grad()
def reinforce(counts, contexts, targets):
    votes = F.one_hot(targets.clamp_min(0), counts.shape[1]) * (targets >= 0)[:, None]
    counts.index_add_(0, contexts, votes.to(counts))


class Reference(NamedTuple):
    contexts: torch.Tensor
    addresses: torch.Tensor
    weights: torch.Tensor
    forms: tuple
    values: torch.Tensor
    paired_empty: tuple = ()

    def credit(self, model, values, present):
        from What import PlacedText
        contexts = self.contexts.clone()
        votes = []
        for i, (forms, answer) in enumerate(zip(self.forms, values, strict=True)):
            vote = -1
            if isinstance(answer, str):
                raw = answer.encode('utf8', errors='surrogateescape')
                if isinstance(answer, PlacedText):
                    # A named extent earns local credit for reproducing
                    # one unit, not for echoing an entire surrounding phrase.
                    start = answer.place
                    if raw and forms[NOW][start:start + len(raw)] == raw:
                        contexts[i] = SINGLE
                        vote = NOW
                elif not raw:
                    vote = QUIET
                elif raw in forms:
                    vote = forms.index(raw)
            elif torch.is_tensor(answer) and answer.numel() == 1 and forms[NOW]:
                vote = NOW
            votes.append(vote)
        target = torch.where(present, self.contexts.new_tensor(votes), -1)
        paired = tuple(row for i, row in self.paired_empty if bool(present[i]))
        model._motor_practice.append((contexts, target, paired))

    def menu(self, scores, chooser, act, count):
        # A practiced single native unit pays for one stroke. Keep all
        # menu columns available and let the usual chooser sample them.
        say = self.weights[:, 1:].sum(1)
        quiet = self.weights[:, QUIET]
        done = torch.where(count > 0, say + quiet, quiet)
        speak = torch.where(count > 0, 0., say)
        columns = torch.stack((chooser._look_menu_columns[1], chooser._tree_menu_columns[act]))
        confidence = (say + quiet)[:, None].to(scores)
        residual = scores * (1 - confidence) + scores.tanh() * confidence
        return residual.index_add(1, columns, 6 * torch.stack((done, speak), 1).to(scores))

    def project(self, activity):
        # A pointer competes with the dense inverse at a common scale.
        # Untrained or unavailable references leave the inverse untouched.
        ids = self.addresses[:, 1:]
        weights = self.weights[:, 1:] * (ids >= 0)
        address = ids.clamp_min(0).T
        proposal = torch.zeros_like(activity).scatter_add(0, address, weights.T.to(activity))
        # A resolved name and its native intensity are two aspects of
        # the same stroke. Neither is offered before a reciprocal link.
        atom = self.values
        joint = weights[:, NOW - 1] * (atom >= 0)
        proposal = proposal.scatter_add(0, atom.clamp_min(0)[None], joint[None].to(activity))
        strength = weights.sum(1).to(activity)
        scale = activity.abs().amax(0).clamp_min(1.)
        return activity * (1. - strength) + proposal * scale


@torch.no_grad()
def associated_form(weights, atom, names):
    """Recover a single lexical partner from learned joint receptive rows.

    Each modality gets half the unit budget and a paired step moves halfway
    to that target. Subsequent assignments can decay both columns
    together. Compare relative weights on a common row.
    """
    if not names or not len(weights):
        return -1
    # Simultaneous receptive columns decay together, even on a row
    # later shared by another pair. A later half step halves both.
    scalar, lexical = weights[:, atom, None], weights[:, names]
    weaker, stronger = torch.minimum(scalar, lexical), torch.maximum(scalar, lexical)
    # Above the initial full-row scale, and closer in log strength
    # to the same assignment than to the next half-step.
    paired = (weaker > max(2. ** -5, 1. / weights.shape[1])) & (weaker > stronger * 2. ** -.5)
    matches = paired.any(0).nonzero().flatten().tolist()
    return names[matches[0]] if len(matches) == 1 else -1


def empty_scalar_partner(counts):
    """A scalar place without a what can co-occur with a named form.

    Keep this association separate from positive intensity atoms. Missing
    input never invokes it. Do not choose between competing observations.
    """
    learned = counts.nonzero().flatten().tolist()
    return learned[0] if len(learned) == 1 else -1


def prepare(model, batch, device, spans):
    from FieldReverse import spelling
    from What import WhatRelation
    owner = model._concept_owner()
    basic = owner.basic_percepts
    field = getattr(owner, '_percept_field', None)
    if field is None or not field.keys or not field.values.shape[2]:
        return None
    rows = [r for _, r in field.keys]
    live = field.values[..., 0].amax(2).T.detach() > 0
    if len(live) != batch:
        return None
    # Only decode forms present somewhere in this opening.
    active_columns = live.any(0).nonzero().flatten().tolist()
    forms = {r: spelling(basic, r) for r in (rows[j] for j in active_columns) if r not in basic.place_rows
             and r not in basic.conjunctions and not basic.is_value(r)}
    model._check_recall_batch(batch)
    history = model.__dict__.get('_percept_delay_rows', {})
    questions = getattr(model, '_sentence_answer_questions', ()) or ()
    from GroundedSequence import observed
    cues = observed(model)
    contexts, addresses, witnesses, atoms = [], [], [], []
    empty_places = getattr(model, '_empty_scalar_places', ())
    paired_empty = []
    multiple = ((spans[..., 1] > spans[..., 0]).sum(1) > 1).tolist()
    for i, mask in enumerate(live[:, active_columns].tolist()):
        active_rows = [rows[j] for j, active in zip(active_columns, mask, strict=True)
                       if active and forms.get(rows[j])]
        current = max(active_rows, key=lambda r: len(forms[r]), default=-1)
        atom = -1
        cue = cues[i] if i < len(cues) else None
        if cue is not None:
            links = owner.definitions
            if cue in links.word_ids:
                word = cue
                partners = links.objects(cue)
                obj = partners[0] if len(partners) == 1 else None
            else:
                obj = cue
                partners = links.words(cue)
                word = partners[0] if len(partners) == 1 else None
            if (obj is not None and word is not None and len(links.words(obj)) == 1
                    and len(links.objects(word)) == 1):
                values = [r for r in owner.concept_percepts(owner._concept_row_of(obj)) if basic.is_value(r)]
                names = owner.concept_percepts(owner._concept_row_of(word))
                if len(values) == 1 and len(names) == 1:
                    current, atom = names[0], values[0]
                    forms[current] = spelling(basic, current)
        scalar = getattr(model, '_scalar_present', {}).get(i)
        if i in empty_places:
            counts = model.motor_network.empty_scalar_counts
            if 0 <= current < len(counts) and forms[current].isalnum():
                paired_empty.append((i, current))
            elif current < 0:
                partner = empty_scalar_partner(counts)
                if 0 <= partner < len(basic.index):
                    current = partner
                    forms[current] = spelling(basic, current)
        if current < 0 and scalar is not None:
            weights = getattr(owner.order_zero, 'candidate_weight', None)
            if weights is not None:
                names = [r for r in range(len(basic.index)) if r not in basic.place_rows
                         and r not in basic.conjunctions and not basic.is_value(r) and spelling(basic, r)]
                current = associated_form(weights, scalar['percept'], names)
                if current >= 0:
                    forms[current] = spelling(basic, current)
        atoms.append(atom)
        whole = forms.get(current, b'')
        q = questions[i] if i < len(questions) else None
        past = q is not None and q.relation is WhatRelation.PAST
        distance = abs(q.offset) if past else 1
        prior = history.get(i, ())
        previous = prior[-distance] if len(prior) >= distance else -1
        older = spelling(basic, previous) if 0 <= previous < len(basic.index) else b''
        # A part must be an independently active form of this observation.
        parts = [r for r in active_rows if forms[r] != whole and forms[r].isalnum() and forms[r] in whole]
        part = max(parts, key=lambda r: (whole.rfind(forms[r]) + len(forms[r]), len(forms[r])), default=-1)
        if past:
            context = TEMPORAL
        elif q is not None and q.prompt is not None:
            context = PROMPTED
        elif i not in empty_places and scalar is None and atom < 0 and older and whole.startswith(older) and whole.isalnum():
            context = REPEATED if whole == older else EXTENDED
        else:
            context = MULTIPLE if multiple[i] or len(whole.split()) > 1 else SINGLE
        contexts.append(context)
        addresses.append((-1, previous, current, part))
        witnesses.append((b'', older if past else b'', whole, forms.get(part, b'')))
    index = torch.tensor(contexts, device=device)
    weights = distribution(model.motor_network.reference_counts, index)
    return Reference(index, torch.tensor(addresses, device=device), weights,
                     tuple(witnesses), torch.tensor(atoms, device=device), tuple(paired_empty))
