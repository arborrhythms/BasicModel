"""The STM tree as the chooser reads it (item 1.4; Alec, 2026-12-04).

The chooser reads the tree node by node in prefix order: each operator
before what it took, visiting a conditioning operand first. Stored left
and right roles retain their meaning. A node is shown as a small row, not as its graph:

- what it **is**, on the grammar's seats (the formal arguments of its
  operators, ``PartsOfSpeech.arguments``): a leaf's membership of each seat,
  read from its value (``PartsOfSpeech.value_scores``); an operator's node is
  what its operator gives (its ``argout`` seat);
- what it **takes**: an operator's ``argin`` seats, nothing for a leaf;
- **flags**: whether it is an operator, how many arguments it takes and how
  many it has (so an operator with an argument still open is seen as
  pending), which argument of its parent it is, and where it stands on the
  vine.

A word and an operator are described on the same seats, so that fitting a
word to an operator's argument is a comparison the chooser can learn; no
word class is given. Nothing here names a part of speech or an operator of
any one grammar: the seats are whatever the grammar declares. The item 1.3
grammar (``doc/plans/2026-12-04-new-proposal-for-language.md``) applies an
operator first and then each of its arguments in turn; a node's count of
arguments taken and had, and its place under its parent, are what such a
pending application reads here.
"""
import torch
from torch import nn
import torch.nn.functional as F

from Memory import STMChunks

# is operator, arguments taken / 2, arguments had / 2, arguments open / 2,
# first argument of its parent, second argument, on the vine, nearness to
# the end of the vine.
FLAGS = 8


def seat_tables(language, *, device=None, dtype=None):
    """Each operator of the grammar on its seats: its concept ``[O]``, the
    seats it takes ``[O, A]`` (``argin``) and the seat it gives ``[O, A]``
    (``argout``)."""
    speech = language.parts_of_speech
    op_syms = speech._operation_symbols
    compiling = torch.compiler.is_compiling()
    key = (
        id(speech), tuple(speech.operations), tuple(speech.arguments),
        id(op_syms), None if op_syms is None else getattr(op_syms, '_version', None),
        device, dtype,
    )
    if not compiling:
        cached = language.__dict__.get('_seat_tables_cache')
        if cached is not None and cached[0] == key:
            return cached[2]
    operations, arguments = speech.operations, speech.arguments
    takes = torch.zeros(len(operations), len(arguments), device=device, dtype=dtype)
    gives = torch.zeros(len(operations), len(arguments), device=device, dtype=dtype)
    for o, name in enumerate(operations):
        for a, argument in enumerate(arguments):
            if argument.rsplit('_argin', 1)[0] == name and '_argin' in argument:
                takes[o, a] = 1.
            elif argument.rsplit('_argout', 1)[0] == name and '_argout' in argument:
                gives[o, a] = 1.
    syms_out = op_syms if device is None else op_syms.to(device)
    result = (syms_out, takes, gives)
    if not compiling:
        language.__dict__['_seat_tables_cache'] = (key, op_syms, result)
    return result


def menu_seats(language):
    """``[R, A]``: the seats each operator of the menu takes (zero for an
    operator the grammar gives no arguments)."""
    from PartsOfSpeech import operation_name
    speech = language.parts_of_speech
    _, takes, _ = seat_tables(language)
    named = {}
    for rules in (language._compose_binary_rules, language._compose_unary_rules):
        for rule in rules:
            named[rule.method_name] = operation_name(rule)
    rows = torch.zeros(len(language.rule_names), len(speech.arguments))
    for r, name in enumerate(language.rule_names):
        operation = named.get(name)
        if operation in speech.operations:
            rows[r] = takes[speech.operations.index(operation)]
    return rows


def application_prefix(language, tree, *, parent=None):
    """Visit each conditioning child before the operand it will act on."""
    operators = tree[STMChunks.OPERATOR]
    speech = language.parts_of_speech
    op_syms = speech._operation_symbols
    rf_ops = language._right_first_operations
    compiling = torch.compiler.is_compiling()
    key = (
        id(speech), id(op_syms), getattr(op_syms, '_version', None),
        id(rf_ops), getattr(rf_ops, '_version', None), operators.device,
    )
    symbols = None
    if not compiling:
        cached = language.__dict__.get('_right_first_symbols_cache')
        if cached is not None and cached[0] == key:
            symbols = cached[3]
    if symbols is None:
        symbols = op_syms[rf_ops].to(operators.device)
        if not compiling:
            language.__dict__['_right_first_symbols_cache'] = (key, op_syms, rf_ops, symbols)
    right_first = (operators >= 0) & (operators[..., None] == symbols).any(-1)
    return STMChunks.prefix(tree, right_first=right_first, parent=parent)


def prediction_operands(language, tree):
    """Return the cue, binding, operand and owning application seat per stream."""
    speech = language.parts_of_speech
    if 'pending' not in speech.operations and 'change' not in speech.operations:
        return None
    symbols = speech._operation_symbols
    if not symbols.numel():
        return None
    end = STMChunks.at(tree)
    rows = torch.arange(len(end), device=end.device)
    ops, children = tree[STMChunks.OPERATOR], tree[STMChunks.CHILDREN]

    def marked(slot, name):
        symbol = symbols[speech.operations.index(name)]
        return (slot >= 0) & (symbol >= 0) & (ops[rows, slot.clamp_min(0)] == symbol)

    anchor = torch.full_like(end, -1)
    cue, operand = anchor, anchor
    addressed = torch.zeros_like(end, dtype=torch.bool)
    if 'pending' in speech.operations:
        before = STMChunks.at(tree, 1)
        opening = marked(end, 'pending')
        taking = marked(before, 'pending') & ~opening
        anchor = torch.where(opening, end, torch.where(taking, before, -1))
        operand = torch.where(taking, end, -1)
        # An operator can stay open while two or more following entries
        # are being reduced to its single argument.
        symbol = symbols[speech.operations.index('pending')]
        places = tree[STMChunks.STACK]
        waiting = (symbol >= 0) & (ops == symbol) & (places >= 0)
        place, slot = places.masked_fill(~waiting, -1).max(-1)
        building = (anchor < 0) & (place >= 0) & (place < tree[STMChunks.DEPTH] - 2)
        anchor = torch.where(building, slot, anchor)
        if 'compound' in speech.operations:
            # Once the two vine entries have been joined, the same references
            # live under the phrase. A compound without a pending child is inert.
            left, right = children[rows, end.clamp_min(0)].unbind(-1)
            kept = marked(end, 'compound') & marked(left, 'pending') & (right >= 0)
            anchor = torch.where(kept, left, anchor)
            operand = torch.where(kept, right, operand)
        cue = torch.where(anchor >= 0, children[rows, anchor.clamp_min(0), 0], -1)
        addressed = anchor >= 0
    if 'change' in speech.operations:
        legacy = marked(end, 'change')
        left, right = children[rows, end.clamp_min(0)].unbind(-1)
        anchor = torch.where(legacy, end, anchor)
        cue = torch.where(legacy, right, cue)
        operand = torch.where(legacy, left, operand)
        addressed = addressed & ~legacy
    return cue.clamp_min(0), (cue >= 0) & (operand >= 0), operand.clamp_min(0), anchor, addressed


def node_rows(language, tree):
    """The tree in prefix order, each node as its row: ``is`` and ``takes``
    ``[B, C, A]``, ``flags`` ``[B, C, FLAGS]`` and ``valid`` ``[B, C]`` (a
    row's nodes first, in order). Detached: the chooser reads the tree as
    given."""
    speech = language.parts_of_speech
    parent_all = STMChunks.parents(tree)
    order = application_prefix(language, tree, parent=parent_all)
    valid = order >= 0
    index = order.clamp_min(0)
    children, stack, depth = tree[STMChunks.CHILDREN], tree[STMChunks.STACK], tree[STMChunks.DEPTH]
    value = STMChunks.gather(tree[STMChunks.BUFFER], index).detach()
    seats = len(speech.arguments)
    fits = speech.value_scores(value) if seats else value.new_zeros(*index.shape, 0)
    operator = tree[STMChunks.OPERATOR].gather(1, index)
    symbols, takes, gives = seat_tables(language, device=value.device, dtype=value.dtype)
    match = ((operator[..., None] == symbols) & valid[..., None]).to(value)
    takes, gives = match @ takes, match @ gives
    is_operator = (operator >= 0) & valid
    left, right = (children[..., side].gather(1, index) for side in (0, 1))
    had = ((left >= 0).to(value) + (right >= 0).to(value))
    taken = takes.sum(-1)
    parent = parent_all.gather(1, index)
    above = children.gather(1, parent.clamp_min(0)[..., None].expand(-1, -1, 2))
    first = (parent >= 0) & (above[..., 0] == index)
    second = (parent >= 0) & (above[..., 1] == index)
    place = stack.gather(1, index)
    on_vine = (place >= 0) & valid
    near = torch.where(on_vine, 1. / (depth[:, None] - place).clamp_min(1).to(value), 0.)
    flags = torch.stack((is_operator.to(value), taken / 2, had / 2, (taken - had).clamp_min(0) / 2,
                         first.to(value), second.to(value), on_vine.to(value), near), -1)
    keep = valid[..., None].to(value)
    return {'is': torch.where(is_operator[..., None], gives, fits.to(value)) * keep,
            'takes': takes * keep, 'flags': flags * keep, 'valid': valid}


def _pooled(seat_match, flag_weight, rows, queries):
    """Pool node kinds and structural flags over prefix-order nodes for each query."""
    kinds, flags, valid = rows['is'], rows['flags'], rows['valid']
    logits = torch.einsum('ra,ac,bnc->brn', queries.to(kinds), seat_match.to(kinds), kinds)
    logits = logits + (flags @ flag_weight.to(flags))[:, None, :]
    logits = logits.masked_fill(~valid[:, None, :], -torch.inf)
    some = valid.any(-1)[:, None, None]
    attention = torch.where(some, logits, 0.).softmax(-1) * valid[:, None, :] * some
    return torch.einsum('brn,bnp->brp', attention.to(kinds), torch.cat((kinds, flags), -1))


def read(seat_match, flag_weight, projection, rows, queries):
    """``[B, R, H]``: for each operator of the menu, what it reads of the
    tree. Its attention over the nodes is how well each node is what the
    operator takes (``queries`` ``[R, A]``, through ``seat_match`` ``[A, A]``)
    and the node's flags (``flag_weight``); what it reads is the nodes' rows
    under that attention, through ``projection`` (which starts at zero, so
    the read changes no score until it is taught)."""
    pooled = _pooled(seat_match, flag_weight, rows, queries)
    return pooled @ projection.to(pooled).T


def read_scores(seat_match, flag_weight, projection, out_weight, rows, queries):
    """``[B, R]``: associative prefix-tree contribution projected straight to menu scores."""
    pooled = _pooled(seat_match, flag_weight, rows, queries)
    eff = out_weight.to(pooled) @ projection.to(pooled)
    return F.linear(pooled, eff).squeeze(-1)
