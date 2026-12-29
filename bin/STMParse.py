"""The parse written by the chooser, with static names in each trial's carry.

Heads use Memory's native typed references. Occurrences name input columns;
the close translates them to located Ideas names. Each structural column owns
two Relations rows, so an application needs neither allocation nor a host read.
"""
from typing import NamedTuple

import torch

from Memory import OCCURRENCE, SYMBOL, RELATION, ParseFrontier


class PackedParse(NamedTuple):
    """Immutable trace for the kept sentence and later inspection."""
    positions: torch.Tensor
    actions: torch.Tensor
    targets: torch.Tensor
    columns: torch.Tensor
    roots: torch.Tensor
    pairs: torch.Tensor
    active: torch.Tensor


push = ParseFrontier.push_head
record_arrival = ParseFrontier.record_arrival


def _apply_core(before, after, applied, kind, local_op, position, stack_arity,
                column, pairs, order, symbols, binary_operators, unary_operators):
    """Pure-tensor core of STMParse.apply for whole-region compilation."""
    active = applied & ((kind == 1) | (kind == 2))
    pos = torch.where(kind == 2, position, 0)
    col = column.expand_as(applied)
    # Both catalog reads are legal even when only the other kind applies.
    def operator(table):
        if table.numel() == 0:
            return torch.zeros_like(col)
        return table[local_op.clamp(0, table.numel() - 1)]
    op = symbols[torch.where(kind == 2, operator(unary_operators), operator(binary_operators))]
    result, order = ParseFrontier.stamp_head(after, pos, col, applied, active, order)
    result = list(result)
    target = ParseFrontier.at(after, pos)
    result[ParseFrontier.OPERATOR] = ParseFrontier.write(after[ParseFrontier.OPERATOR], target, op, active)
    # Legacy standalone callers request an immediate snapshot.
    if pairs.size(1):
        pairs = ParseFrontier.pairs(result, pairs.size(1))
    return tuple(result), pairs, order


def apply(before, after, choice, column, pairs, order, symbols, binary_operators, unary_operators,
          *, _regions=None):
    """Compatibility snapshot for standalone readers of the old API."""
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


roots = ParseFrontier.parse_roots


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
    # Parallel unary nodes have physical addresses beyond the turn window.
    # Visit those dependencies before their consumer, preserving turn order
    # for ordinary independent applications. Shared operands are emitted once.
    def priority(row):
        return (turns[row // 2], row % 2) if row < 2 * n_turns else (n_turns + 1, row)
    for row in sorted(reachable, key=priority):
        todo = [(row, False)]
        visiting = set()
        while todo:
            index, ready = todo.pop()
            if index in translated:
                continue
            if ready:
                compact.append(tuple(reference(head) for head in records[index]))
                translated[index] = len(compact) - 1
                visiting.remove(index)
                continue
            if index in visiting:
                raise ValueError('cyclic parse reference')
            visiting.add(index)
            todo.append((index, True))
            todo.extend((value, False) for tag, value in reversed(records[index]) if tag == RELATION)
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
