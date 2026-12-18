"""The parse written by the chooser, with static names in each trial's carry.

Heads use Memory's native typed references. Occurrences name input columns;
the close translates them to located Ideas names. Each structural column owns
two Relations rows, so an application needs neither allocation nor a host read.
"""
from typing import NamedTuple

import torch

from Memory import OCCURRENCE, SYMBOL, RELATION, STMChunks


class PackedParse(NamedTuple):
    """Immutable trace for the kept sentence and later inspection."""
    positions: torch.Tensor
    actions: torch.Tensor
    targets: torch.Tensor
    columns: torch.Tensor
    roots: torch.Tensor
    pairs: torch.Tensor
    active: torch.Tensor


def push(state, word, gate):
    index = STMChunks.at(state)
    word = torch.as_tensor(word, device=index.device).expand_as(index)
    head = torch.stack((torch.full_like(index, OCCURRENCE), word), -1)
    result = list(state)
    result[STMChunks.HEADS] = STMChunks.write(state[STMChunks.HEADS], index, head, gate.reshape(-1))
    return tuple(result)


def record_arrival(events, position, order, depth, committed):
    """One parse address per source position, even for several percepts.

    An operator already refers to the first arrival. Replacing its stamp
    would move its operand past the operator in program().
    """
    seen = events[..., 0] >= 0
    first = committed & ~seen.gather(1, position[:, None]).squeeze(1)
    stamp = torch.stack((order.amax(-1) + 1, seen.sum(-1), depth), -1)
    return STMChunks.write(events, position, stamp, first)


def _apply_core(before, after, applied, kind, local_op, position, stack_arity,
                column, pairs, order, symbols, binary_operators, unary_operators):
    """Pure-tensor core of STMParse.apply for whole-region compilation."""
    active = applied & ((kind == 1) | (kind == 2))
    bind = (stack_arity == 1) if stack_arity is not None else torch.zeros_like(active)
    binary = (kind == 1) & ~bind
    pos = torch.where(kind == 2, position, 0)
    left_at = STMChunks.at(before, torch.where(binary, 1, pos))
    right_at = STMChunks.at(before)
    left = STMChunks.gather(before[STMChunks.HEADS], left_at.clamp_min(0))
    right = STMChunks.gather(before[STMChunks.HEADS], right_at.clamp_min(0))
    col = column.expand_as(left_at)
    # Both catalog reads are legal even when only the other kind applies.
    def operator(table):
        if table.numel() == 0:
            return torch.zeros_like(left_at)
        return table[local_op.clamp(0, table.numel() - 1)]
    op = symbols[torch.where(kind == 2, operator(unary_operators), operator(binary_operators))]
    children = torch.stack((left, right), -2)
    pairs = STMChunks.write(pairs, 2 * col, children, active & binary)
    operand = torch.where(binary[:, None], torch.stack((torch.full_like(col, RELATION), 2 * col), -1), left)
    parent = torch.stack((torch.stack((torch.full_like(op, SYMBOL), op), -1), operand), -2)
    pairs = STMChunks.write(pairs, 2 * col + 1, parent, active)
    order = STMChunks.write(order, col, order.amax(-1) + 1, applied)
    target = STMChunks.at(after, pos)
    head = torch.stack((torch.full_like(col, RELATION), 2 * col + 1), -1)
    result = list(after)
    result[STMChunks.HEADS] = STMChunks.write(after[STMChunks.HEADS], target, head, active)
    # A swap exchanged the two sides of one binary node in the tree; its
    # pair record, two rows before its head's, follows them.
    changed = (before[STMChunks.CHILDREN] != after[STMChunks.CHILDREN]).any(-1)
    swapped = applied & (kind == 3) & changed.any(-1)
    node = changed.long().argmax(-1)
    named = STMChunks.gather(after[STMChunks.HEADS], node[:, None])[:, 0]
    swapped = swapped & (named[:, 0] == RELATION)
    row = (named[:, 1] - 1).clamp_min(0)
    sides = STMChunks.gather(pairs, row[:, None])[:, 0]
    pairs = STMChunks.write(pairs, row, sides.flip(-2), swapped)
    return tuple(result), pairs, order


def apply(before, after, choice, column, pairs, order, symbols, binary_operators, unary_operators,
          *, _regions=None):
    """Write op(L,R) or op(L); a swap exchanges the two sides of the pair
    record of the binary node STMChunks.apply_choice swapped. A swap creates
    no parse node.
    """
    col = column if torch.is_tensor(column) and column.device == pairs.device else torch.as_tensor(column, device=pairs.device)
    fn = _apply_core
    if _regions is not None and not torch.compiler.is_compiling():
        # The packed word window can change across bricks. Each parse
        # column owns one order and two pair records, independent of B.
        for table in (order, pairs):
            if table.size(1) > 1:
                torch._dynamo.maybe_mark_dynamic(table, 1)
        fn = _regions['stm_parse_apply']
    return fn(before, after, choice.applied, choice.kind, choice.local_op,
              choice.position, choice.stack_arity, col, pairs, order,
              symbols, binary_operators, unary_operators)


def roots(state):
    """The vine's entries from the head to the end, padded with empty references."""
    indices = STMChunks.vine(state)
    heads = STMChunks.gather(state[STMChunks.HEADS], indices.clamp_min(0))
    return torch.where((indices >= 0)[:, :, None], heads, 0)


def copy_pairs(pairs, roots, words, names, order):
    """One host close: translate reachable, already-written pairs into Relations.

    Compact in column order, preserving the native allocator's write order.
    This walks references; it does not replay choices or a reduction stack.
    """
    n_pairs, n_turns, n_roots = pairs.numel(), order.numel(), roots.numel()
    flat = torch.cat((pairs.reshape(-1), order.reshape(-1), roots.reshape(-1), words.reshape(-1))).tolist()
    i0 = n_pairs
    i1 = i0 + n_turns
    i2 = i1 + n_roots
    p_flat = flat[:i0]
    records = [((p_flat[k], p_flat[k + 1]), (p_flat[k + 2], p_flat[k + 3])) for k in range(0, n_pairs, 4)]
    turns = flat[i0:i1]
    r_flat = flat[i1:i2]
    heads = [(r_flat[k], r_flat[k + 1]) for k in range(0, n_roots, 2) if r_flat[k]]
    occurrences = dict(zip(flat[i2:], names, strict=True))
    reachable = set()
    todo = list(heads)
    while todo:
        tag, value = todo.pop()
        if tag == RELATION and value not in reachable:
            if not 0 <= value < len(records):
                raise ValueError('parse reference is outside its trial')
            reachable.add(value)
            todo.extend(records[value])
    compact = []
    translated = {}
    def reference(head):
        tag, value = head
        if tag == OCCURRENCE:
            return tag, occurrences[value]
        if tag == RELATION:
            return tag, translated[value]
        if tag != SYMBOL:
            raise ValueError('parse contains an empty operand')
        return tag, value
    for row in sorted(reachable, key=lambda row: (turns[row // 2], row % 2)):
        compact.append(tuple(reference(head) for head in records[row]))
        translated[row] = len(compact) - 1
    head = None
    for root in reversed(heads):
        root = reference(root)
        if head is None:
            head = root
        else:
            compact.append((root, head))
            head = RELATION, len(compact) - 1
    return compact, head


def program(word_events, order, kind, local, offsets, word_owners, owners, sentence,
            binary_count, stop, target_width):
    """Pack the carry's existing events; topology remains exclusively in heads.

    A word records the next application ordinal at its arrival and its own
    fixation rank. Sorting these immutable stamps interleaves arrivals and
    choices without a reduction-stack replay or a guess from source columns.
    """
    batch, width = word_events.shape[:2]
    wanted = sentence if torch.is_tensor(sentence) else torch.full_like(order[:, :1], sentence)
    words_live = (word_events[..., 0] >= 0) & (word_owners == wanted)
    ops_live = (order >= 0) & (owners == wanted)
    ranks = torch.where(words_live, word_events[..., 1], torch.iinfo(torch.long).max)
    positions = ranks.argsort(dim=1, stable=True)
    words_live = words_live.gather(1, positions)
    positions = torch.where(words_live, positions, -1)
    stamps = word_events[..., 0].gather(1, positions.clamp_min(0))
    word_actions = torch.stack((torch.zeros_like(positions), torch.full_like(positions, -1),
        torch.arange(width, device=order.device)[None].expand(batch, -1)), -1)
    # A unary rule's third number is its depth; a swap's, here, the trace
    # column of the binary rule that made its node, named below by action.
    op_actions = torch.stack((kind, local, torch.where((kind == 2) | (kind == 3), offsets, -1)), -1)
    actions = torch.cat((word_actions, op_actions), 1)
    live = torch.cat((words_live, ops_live), 1)
    stamps = torch.cat((2 * stamps, 2 * order + 1), 1)
    slots = torch.cat((torch.full_like(positions, -1),
        torch.arange(order.shape[1], device=order.device)[None].expand(batch, -1)), 1)
    take = torch.where(live, stamps, torch.iinfo(torch.long).max).argsort(dim=1, stable=True)
    actions = torch.where(live[..., None], actions, -1).gather(1, take[..., None].expand(-1, -1, 3))
    columns = torch.where(live, slots, -1).gather(1, take)
    # The reading replays a swap by the action that made its node
    # (ReadingIndex): each trace column's place among the actions.
    places = torch.arange(take.shape[1], device=order.device)[None].expand(batch, -1)
    placed = torch.full((batch, order.shape[1] + 1), -1, dtype=places.dtype, device=order.device)
    placed = placed.scatter(1, torch.where(columns >= 0, columns, order.shape[1]), places)[:, :-1]
    swaps = actions[..., 0] == 3
    made = placed.gather(1, actions[..., 2].clamp(0, order.shape[1] - 1))
    actions = torch.cat((actions[..., :2], torch.where(swaps, torch.where(actions[..., 2] >= 0, made, -1),
                                                       actions[..., 2])[..., None]), -1)
    count = live.sum(1, keepdim=True)
    from Meaning import require_sentence_tensor
    require_sentence_tensor((count <= target_width).all(), 'parse events exceed their constructed capacity')
    targets = torch.where(actions[..., 0] == 0, stop,
        torch.where(actions[..., 0] == 2, binary_count + actions[..., 1], actions[..., 1]))
    reverse = count - 1 - torch.arange(target_width, device=order.device)
    targets = torch.where(reverse >= 0, targets.gather(1, reverse.clamp(0, targets.shape[1] - 1)), -1)
    return positions, actions[:, :target_width], targets, columns[:, :target_width]


def closing_points(record, roots, values, active):
    """Resolve the retained vine from the numerical journal on the device.

    The parse stores ordinary occurrence columns and odd operator-pair
    handles. A failed reduction can leave a forest of such operands. The
    writer, like the end-state reader, takes the newest operand first.
    """
    from Meaning import require_sentence_tensor
    depth = record.end_depth
    kind, address = roots.unbind(-1)
    count = (kind != 0).long().sum(1)
    partial = torch.where(active & (depth < 0) & (count > 1), count, 0)
    width = max(roots.shape[1], record.end_slots.shape[1])
    size = record.end_slots.shape[-1]
    slot = torch.arange(width, device=depth.device)[None]
    take = (partial[:, None] - 1 - slot).clamp_min(0)
    kind, address = kind.gather(1, take), address.gather(1, take)
    word = (kind == OCCURRENCE) & (address >= 0) & (address < record.word_values.shape[1])
    op = ((kind == RELATION) & (address >= 0) & (address % 2 == 1)
          & (address < 2 * values.shape[1]))
    require_sentence_tensor((slot >= partial[:, None]) | word | op,
                            'partial reading has an unavailable operand', streams=True)
    def gather(bank, index):
        if not bank.shape[1]:
            return bank.new_zeros(len(depth), width, size)
        return bank.gather(1, index.clamp(0, bank.shape[1] - 1)[..., None].expand(-1, -1, size))
    points = torch.where(word[..., None], gather(record.word_values, address),
                         gather(values[..., 2*size:3*size], address // 2))
    completed = torch.nn.functional.pad(record.idea_slots, (0, 0, 0, width - record.idea_slots.size(1)))
    return torch.where((partial > 0)[:, None, None], points, completed), partial
