"""What a look returned, read at one time and standing in the syntax as the
result of a composing operation.

The compose loop holds one operator for each composing operation of the
grammar that has one result seat (:func:`kinds`): ``<op>Fragment``, whose part
of speech is the seat ``<op>_argout1``. The round's chooser takes it as it
takes ``attend`` and ``done`` (:meth:`OperationSelectionLayer.choose_look`).
At its round the look is made as ``attend`` makes it. The unread known words
the look returned (:func:`run`) give the order-zero field of those words
alone (:func:`knowing`); the idea stack reads it to one idea (:func:`read`),
as it reads a sentence's open field (``IdeaRead``). The word taken arrives as
one node of the syntax in place of the words and of the operation that would
have composed them (:func:`as_node`): its value is the read idea, its part of
speech the seat, and it carries up the words' occupations where the
operation's flow carries any (``PartsOfSpeech.flow_mask``). The other words
of the run are read with it and do not arrive. No form, row or symbol is
made for the run. A fragment runs only once its flag is raised
(``rulesAvailable`` names it, or :data:`ALL` names every one); while none
runs, a look makes no read for one.

System 2 teaches it (:func:`complete`), whether or not it runs. At a kept
sentence's close, on a path that took no fragment, each constituent composed
one operation at a time gives two targets: its composed point (the compose's
value at that node) for the read of its words, and its operation for which
fragment is taken at the round whose look took its first word, from the
round's scores before what runs masks them.
"""
import math

import torch
import torch.nn.functional as F

SUFFIX = 'Fragment'
# The token of ``rulesAvailable`` that names every fragment operator; ``*``
# names every operator that is not one.
ALL = '*' + SUFFIX
# The operations that read a word into a leaf (the reducer's reference
# leaves): a fragment stands for no leaf.
LEAF_READINGS = ('symbolize', 'interpret', 'sign')


def kinds(rules):
    """``(name, seat)`` for each operation of ``rules`` with one result seat
    ``<op>_argout1``, in their order: ``<op>Fragment`` and that seat. A leaf's
    reading (:data:`LEAF_READINGS`), an operation of two results and a rule
    of the field have none."""
    from PartsOfSpeech import operation_name
    found = {}
    for rule in rules:
        name = operation_name(rule)
        outputs = tuple(part.strip() for part in str(rule.lhs).split(',') if part.strip())
        if (not name or name in LEAF_READINGS or outputs != (f'{name}_argout1',)
                or getattr(rule, 'stm_field', False)):
            continue
        found.setdefault(name, outputs[0])
    return tuple((name + SUFFIX, seat) for name, seat in found.items())


def operation(name):
    """The operation a fragment operator ``name`` stands for."""
    return name.removesuffix(SUFFIX)


def held(model):
    """The fragment kinds of the model's compose loop, ``(name, seat)``."""
    layer = model._stm_reducer()
    return () if layer is None else layer.fragment_kinds


def knowing(owner, bank, words):
    """The order-zero field ``[B, n0, 2]`` of a look over the word slots
    ``words`` ``[B, W]`` of ``bank``: each occurrence present at its own activity
    where its word is in ``words``, and absent elsewhere. Nothing is
    published and nothing is kept."""
    from BasicPercepts import reading_scope
    held = (reading_scope(bank, words.shape[1]) & words[:, :, None]).any(1)
    activity = torch.where(held, bank.activity, torch.zeros_like(bank.activity))
    with torch.no_grad():
        evidence = owner.cs_read_bank(bank, activity, publish=False, keep=False)
    return evidence.amax(2).transpose(0, 1)[:, :owner._order_caps()[0]].detach()


def read(owner, field):
    """The idea ``[B, D]`` read from an order-zero field ``[B, n0, 2]``."""
    return owner.idea_stack(field.transpose(-1, -2))


def run(state, extent, index, rows):
    """The words ``[B, W]`` a look returned that a fragment reads: the known
    words in the look's extent not read yet and no delimiter, with the word
    taken, ``index``, in the rows ``rows``."""
    B, W = state.known.shape
    width = min(W, extent.shape[1])
    inside = F.pad(extent[:, :width], (0, W - width))
    taken = torch.arange(W, device=index.device)[None] == index[:, None]
    words = (inside & ~state.accepted & state.known & ~state.delimiters) | taken
    return words & rows[:, None] & (index[:, None] >= 0)


def take(model, state, bank, extent, index, rows, kind):
    """The fragment taken at a look: in the rows ``rows`` whose round took
    fragment ``kind`` ``[B]`` (``-1`` where none), the run, the rows taking it
    ``[B]``, the kind, and the read idea ``[B, D]``. None where the model has
    no idea stack."""
    owner = model._concept_owner()
    if bank is None or getattr(owner, 'idea_stack', None) is None:
        return None
    taking = rows & (kind >= 0)
    words = run(state, extent, index, taking)
    idea = read(owner, knowing(owner, bank, words))
    return dict(run=words, taking=taking, kind=torch.where(taking, kind, -1), idea=idea)


def occupation(language, table, run, kind, rows):
    """A fragment node's part of speech in the word table's terms, ``[B, A]``:
    the occupations ``table`` ``[B, W, A]`` of its words summed where its
    operation carries words up, none where it carries none, and its seat at
    one. The head among the words is not known without the operands, so
    every word is carried."""
    seats, flows = language._fragment_seats, language._fragment_flows
    at = kind.clamp_min(0)
    carried = (table * run[..., None].to(table)).sum(1) * flows[at][:, None].to(table)
    seat = F.one_hot(seats[at], table.shape[-1]).to(table)
    node = torch.maximum(carried, seat)
    return torch.where(rows[:, None], node, 0.)


def node_input(model, payload, index, rows, held):
    """The arriving value and part-of-speech row of the fragment at this look."""
    if held is None:
        return payload, None
    taking = rows & held['taking'] & (held['index'] == index)
    event, atom = payload[0], payload[6]
    idea = held['idea'] if torch.is_grad_enabled() else held['idea'].detach()
    if event.shape[-1] == idea.shape[-1]:
        event = torch.where(taking[:, None, None], idea[:, None].to(event), event)
    if atom.shape[-1] == idea.shape[-1]:
        atom = torch.where(taking[:, None], idea.to(atom), atom)
    payload = (event, *payload[1:6], atom, *payload[7:])
    table = getattr(model, '_occupation_word_table', None)
    if not torch.is_tensor(table) or not len(model.languageSpace._fragment_seats):
        return payload, None
    W = table.shape[1]
    words = held['run'][:, :W]
    words = F.pad(words, (0, W - words.shape[1]))
    ar = torch.arange(len(taking), device=table.device)
    slots = (index if torch.is_tensor(index) and index.ndim else
             torch.as_tensor(index, device=table.device).expand(len(taking))).clamp(0, W - 1)
    node = occupation(model.languageSpace, table.detach(), words, held['kind'], taking)
    return payload, (slots, torch.where(taking[:, None], node.to(table), table[ar, slots]))


def as_node(model, payload, index, rows, held):
    """Expose the fragment's part of speech for a scalar grammar call."""
    payload, entry = node_input(model, payload, index, rows, held)
    if entry is None:
        return payload, None
    slots, value = entry
    table = model._occupation_word_table
    ar = torch.arange(len(slots), device=table.device)
    saved = table[ar, slots].clone()
    with torch.no_grad():
        table[ar, slots] = value

    def restore():
        with torch.no_grad():
            table[ar, slots] = saved
    return payload, restore


def taken(walked, b):
    """The fragments a path's looks took in row ``b``: ``{slot: (kind,
    words)}``, the word taken, the kind and the word slots read with it."""
    found = {}
    if walked is None:
        return found
    for decision in walked.decisions:
        kind = decision.get('fragment_kind')
        if kind is None or int(kind[b]) < 0:
            continue
        words = decision['fragment'][b].nonzero().flatten().tolist()
        found[int(decision['word'][b])] = (int(kind[b]), tuple(words))
    return found


def leaf_positions(model, looks, selected):
    """For each row, the leaf positions of its kept program that stand for
    a fragment taken: the positions in the row's read order of the words
    taken. Empty where the reading has no looks or no read order."""
    orders = getattr(model, '_sentence_read_order', None)
    if torch.compiler.is_compiling() or orders is None or not looks:
        return None
    rows = []
    for b, path in enumerate(selected.tolist()):
        walked = looks[path] if path < len(looks) else None
        slots = taken(walked, b)
        rows.append(frozenset(p for p, slot in enumerate(orders[b]) if slot in slots)
                    if b < len(orders) else frozenset())
    return tuple(rows)


def seat(language, program, at, slots, nodes=None):
    """The part of speech of the parse's node ``at``: an operation's result
    seat ``<op>_argout1``, a fragment's seat where the leaf at ``at`` is a
    fragment taken (``nodes``, :func:`taken`, with the kinds of
    ``language``), None for a word."""
    from PartsOfSpeech import operation_name
    kind, local, word = program.action_index.steps[at]
    if kind == 0:
        slot = slots[word] if 0 <= word < len(slots) else None
        if nodes and slot in nodes:
            return language._fragment_kinds[nodes[slot][0]][1]
        return None
    rules = language._compose_unary_rules if kind == 2 else language._compose_binary_rules
    return f'{operation_name(rules[local])}_argout1'


def constituents(language, program, slots):
    """The constituents of a kept reading: ``(action, words, operation)`` for
    each operation over the word slots ``words`` (``slots`` gives each leaf's
    word slot), the last operation over them where several are."""
    from PartsOfSpeech import operation_name
    index = program.action_index
    under = {}
    found = []
    for at, (kind, local, word) in enumerate(index.steps):
        if kind == 0:
            under[at] = (slots[word],) if 0 <= word < len(slots) else ()
            continue
        if kind == 3:
            continue
        under[at] = tuple(sorted(w for child in index.operands[at] for w in under.get(child, ())))
        words = under[at]
        if not words or len(set(words)) != len(words):
            continue
        parent = index.parents[at]
        if parent is not None and index.steps[parent][0] in (1, 2) and tuple(sorted(
                w for child in index.operands[parent] for w in under.get(child, ()))) == words:
            # The constituent is the last operation over its words, the one
            # its parent reads.
            continue
        rules = language._compose_unary_rules if kind == 2 else language._compose_binary_rules
        found.append((at, words, operation_name(rules[local])))
    return found


def complete(model, observations, selected, present, registry, sid, looks=()):
    """Teach the read and the choice of fragment at the sentence's close. A
    kept path that took a fragment has no composition of those words to
    teach by, so its stream is not taught."""
    if torch.compiler.is_compiling():
        return
    owner = model._concept_owner()
    names = held(model)
    if getattr(owner, 'idea_stack', None) is None or not names:
        return
    bank = model.perceptualSpace.sentence_bank(sid)
    orders = getattr(model, '_sentence_read_order', None)
    if bank is None or orders is None:
        return
    language = model.languageSpace
    by_operation = {operation(name): k for k, (name, _) in enumerate(names)}
    B = len(present)
    W = int(bank.token.max()) + 1 if bank.token.numel() else 0
    idea_error = [[] for _ in range(B)]
    kind_error = [[] for _ in range(B)]
    present_rows = present.nonzero().flatten().tolist()
    selected_rows = selected.tolist() if present_rows else ()
    decision_cache = {}
    for b in present_rows:
        path = int(selected_rows[b])
        walked = looks[path] if path < len(looks) else None
        if walked is None or taken(walked, b):
            continue
        program = observations[path]['entries'][b]
        if program is None or program.operation_values is None or b >= len(orders):
            continue
        slots = list(orders[b])
        if len(slots) != len(program.leaves):
            continue
        # The round whose look took each word pushed: the last look at it.
        cached = decision_cache.get(id(walked))
        if cached is None:
            entries = [d for d in walked.decisions if 'round' in d]
            pushed = torch.stack([d['pushed'].bool() for d in walked.decisions]).tolist() if walked.decisions else []
            words = torch.stack([d['word'].long() for d in walked.decisions]).tolist() if walked.decisions else []
            idxs = torch.stack([d['index'].long() for d in entries]).tolist() if entries else []
            cached = (pushed, words, [(d['round'], idxs[k]) for k, d in enumerate(entries)])
            decision_cache[id(walked)] = cached
        marks, words, entries = cached
        pushed = {word_row[b] for mark_row, word_row in zip(marks, words) if mark_row[b]}
        rounds = {idx_row[b]: rnd for rnd, idx_row in entries if idx_row[b] in pushed}
        for at, words, name in constituents(language, program, slots):
            k = by_operation.get(name)
            if k is None:
                continue
            mask = torch.zeros(B, max(W, words[-1] + 1), dtype=torch.bool, device=bank.token.device)
            mask[b, list(words)] = True
            idea = read(owner, knowing(owner, bank, mask))[b]
            target = program.operation_values[at, 2].detach().to(idea)
            idea_error[b].append((idea - target).square().mean())
            first = min(words, key=slots.index)
            r = rounds.get(first)
            if r is None:
                continue
            # Which fragment is taught whether or not the fragments run yet.
            scores = walked.round_column('scores')[b, r, 2:2 + len(names)]
            kind_error[b].append(-torch.log_softmax(scores, -1)[k])
    for name, errors, category, baseline in (
            ('expectation.fragment', idea_error, 'expectation', 1.),
            ('compose.fragment', kind_error, 'grammar', math.log(max(2, len(names))))):
        rows = torch.tensor([bool(e) for e in errors], device=present.device)
        if not bool(rows.any()):
            continue
        like = next(e[0] for e in errors if e)
        error = torch.stack([torch.stack(e).mean() if e else like.new_zeros(()) for e in errors])
        registry.error(name, error, baseline, mask=rows, category=category)
