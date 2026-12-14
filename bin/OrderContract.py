"""Order variables for sentence operators and the shared STM/LTM tree read.

A contract is part of a grammar operator. The integer in STM identifies
that operator's declaration. It contains no instantiated order. Variable
bindings exist only while applying the operator to its ordered operands.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from itertools import product
from pathlib import Path
import re
import threading
import weakref
import xml.etree.ElementTree as ET

import torch


@dataclass(frozen=True)
class Contract:
    name: str
    sentence: tuple
    variables: tuple
    source: int                  # -1 literal, -2 maximum, otherwise operand index
    delta: int
    open_roles: int = 0

    @classmethod
    def parse(cls, name, sentence, expression, open_roles=0):
        """For instance S[i] S[j] -> REL[i] is written S S:REL and i j:i."""
        left, colon, right = expression.partition(':')
        inputs = tuple(left.split())
        right = right.strip()
        if (not colon or len(inputs) not in (1, 2) or len(sentence) != len(inputs) + 1
                or any(not re.fullmatch(r'[a-z]\w*|\d+', item) for item in inputs)
                or int(open_roles) < 0):
            raise ValueError(f'invalid order declaration for {name}: {expression}')
        if right.isdecimal():
            source, delta = -1, int(right)
        elif len(inputs) == 2 and right == f'max({inputs[0]},{inputs[1]})':
            source, delta = -2, 0
        else:
            match = re.fullmatch(r'([a-z]\w*)([+-]\d+)?', right)
            if not match or match[1] not in inputs:
                raise ValueError(f'ambiguous result order for {name}: {expression}')
            source, delta = inputs.index(match[1]), int(match[2] or 0)
        return cls(name, tuple(sentence), inputs, source, delta, int(open_roles))

    @property
    def arity(self):
        return len(self.variables)

    def category(self, categories):
        if len(categories) != self.arity or any(
                cat not in ('IDEA', 'REL') or expected not in ('S', cat)
                for expected, cat in zip(self.sentence, categories)):
            return None
        output = self.sentence[-1]
        return categories[int(output[1])-1] if output in ('I1', 'I2') else output

    def result(self, operands, limit=None):
        """Resolve scalar or tensor operands. Unknown never binds a variable."""
        if len(operands) != self.arity:
            raise ValueError(f'{self.name} expects {self.arity} operands')
        tensor = torch.is_tensor(operands[0])
        valid = operands[0] >= 0
        for index, key in enumerate(self.variables):
            value = operands[index]
            valid = valid & (value >= 0)
            if limit is not None:
                valid = valid & (value < limit)
            if key.isdecimal():
                valid = valid & (value == int(key))
            elif self.variables.index(key) != index:
                valid = valid & (value == operands[self.variables.index(key)])
        if self.source == -2:
            out = torch.maximum(*operands) if tensor else max(operands)
        elif self.source == -1:
            out = torch.full_like(operands[0], self.delta) if tensor else self.delta
        else:
            out = operands[self.source] + self.delta
        valid = valid & (out >= 0)
        if limit is not None:
            valid = valid & (out < limit)
        if tensor:
            return torch.where(valid, out, -1)
        return out if valid else -1

    def combinations(self, limit):
        """Finite forward rows, usable in reverse by selecting the result."""
        return tuple((*args, out) for args in product(range(limit), repeat=self.arity)
                     if (out := self.result(args, limit)) >= 0)

    def reverse(self, result, limit):
        return tuple(row[:-1] for row in self.combinations(limit) if row[-1] == result)


def _builtins():
    root = ET.parse(Path(__file__).resolve().parents[1] / 'data' / 'complete.grammar')
    for rule in root.findall('Symbolic/compose/rule[@orders]'):
        name = rule.text.split('=')[1].split('(')[0].strip()
        args, result = rule.attrib['sentence'].split(':')
        yield Contract.parse(name, (*args.split(), result), rule.attrib['orders'], rule.get('openRoles', 0))


# Immutable entries. Configuring a second grammar never changes the meaning
# of an identifier held in the first model's tree. Durable records use names.
_contracts = list(_builtins())
_names = {contract.name: i for i, contract in enumerate(_contracts)}
_names['lower_unary'] = _names['lower']


def catalog():
    return {name: _contracts[i] for name, i in _names.items()}


def rule_id(name):
    return _names.get(name, -1)


def rule_name(value):
    return _contracts[value].name if 0 <= value < len(_contracts) else None


def register(contract):
    if contract not in _contracts:
        _contracts.append(contract)
    return _contracts.index(contract)


@lru_cache(maxsize=32)
def _tables(limit, revision, device):
    # Column zero means absent. Positive indices encode both the category
    # and the order. The separate order-only table is for an already typed
    # executor and user interfaces that do not have the operand categories.
    width = 2 * limit + 1
    full = [[[0] * width for _ in range(width)] for _ in range(revision)]
    orders = [[[-1] * (limit + 1) for _ in range(limit + 1)] for _ in range(revision)]
    for index, contract in enumerate(_contracts[:revision]):
        for *args, out in contract.combinations(limit):
            left, right = (args + [-1])[:2]
            orders[index][left+1][right+1] = out
            for cats in product(('IDEA', 'REL'), repeat=contract.arity):
                resolved = contract.category(cats)
                if resolved is None:
                    continue
                inputs = [v + 1 + limit * (c == 'REL') for v, c in zip(args, cats)]
                a, b = (inputs + [0])[:2]
                full[index][a][b] = out + 1 + limit * (resolved == 'REL')
    return (torch.tensor(full, dtype=torch.long, device=device),
            torch.tensor(orders, dtype=torch.long, device=device))


@torch.compiler.assume_constant_result
def tables(limit, revision, device):
    return _tables(limit, revision, device)


def derive(rule_ids, left, right, limit):
    """Parallel applications of already category-checked operands."""
    table = tables(limit, len(_contracts), rule_ids.device)[1]
    valid = ((rule_ids >= 0) & (rule_ids < len(_contracts)) &
             (left >= 0) & (left < limit) & (right >= -1) & (right < limit))
    out = table[rule_ids.clamp(0, len(_contracts)-1),
                (left+1).clamp(0, limit), (right+1).clamp(0, limit)]
    return torch.where(valid, out, -1)


def _inventory_size(ends):
    # This axis enumerates configured conceptual orders. The number of
    # live symbols, nodes, roots and streams remains independent of it.
    if torch.compiler.is_compiling():
        torch._dynamo.mark_static(ends, 1)
        return len(ends.unbind(1))
    return ends.shape[1]


_last_read = threading.local()


def tree_types(state):
    """Reuse the last eager fixed point only while all structural columns agree."""
    from Memory import STMChunks as C
    if torch.compiler.is_compiling() or torch.is_inference_mode_enabled():
        return _resolve_tree_types(state)
    columns = (state[C.ROWS], state[C.BLOCK_ENDS], state[C.CHILDREN],
               state[C.OPERATOR], state[C.RULE])
    if any(t.is_inference() for t in columns):
        return _resolve_tree_types(state)
    # Node values and activations can change independently of topology.
    # Weak references prevent this single-entry cache from pinning a tree.
    stamp = (len(_contracts), *(t._version for t in columns))
    previous = getattr(_last_read, 'entry', None)
    if previous is not None and previous[0] == stamp and all(
            ref() is t for ref, t in zip(previous[1], columns)):
        return tuple(t.clone() for t in previous[2])
    result = _resolve_tree_types(state)
    _last_read.entry = stamp, tuple(map(weakref.ref, columns)), tuple(t.clone() for t in result)
    return result


def _resolve_tree_types(state):
    """Least fixed point of operator signatures over ordered children.

    Resolve leaves first. A shared child is evaluated once per level.
    A structural cycle or missing child cannot bootstrap a positive type.
    """
    from Memory import STMChunks as C
    rows, ends, links = state[C.ROWS], state[C.BLOCK_ENDS], state[C.CHILDREN]
    operators, rules = state[C.OPERATOR], state[C.RULE]
    limit = _inventory_size(ends)
    if not limit:
        return torch.full_like(rows, -1), torch.zeros_like(rows)
    # A bare, seated operator (no grammar application) has the order of
    # its own seat. This is also how hand-built primitive calls are read.
    seats = torch.where((rows < 0) & (rules < 0), operators, rows)
    rank = (seats[..., None] >= ends[:, None, :]).sum(-1)
    seated = torch.where((seats >= 0) & (rank < limit), rank + 1, 0)
    # A seated identity is a stopping point. Applications must still
    # resolve their operands. A malformed or cyclic graph stays unknown.
    known = torch.where((rules == -1) & (links == -1).all(-1), seated, 0)
    primitive = (rules == -1) & (operators >= 0)
    valid_rule = primitive | ((rules >= 0) & (rules < len(_contracts)))
    table = tables(limit, len(_contracts), rows.device)[0]
    left, right = links.unbind(-1)
    unary = right == -1
    N = rows.shape[1]
    valid = valid_rule & (left >= 0) & (left < N) & (right >= -1) & (right < N)
    ids = rules.clamp(0, len(_contracts)-1)
    left_at, right_at = left.clamp(0, N-1), right.clamp(0, N-1)

    def step(current, changed):
        a = current.gather(1, left_at)
        b = torch.where(unary, 0, current.gather(1, right_at))
        ready = valid & (a != 0) & (unary | (b != 0)) & (current == 0)
        output = table[ids, a, b]
        # An off-tree bind reads a resolved reference seat. The dummy
        # option just keeps the mention it was given.
        binding = (rules == _names['bind']) & unary
        output = torch.where(binding, torch.where(seated > 0, seated, a), output)
        output = torch.where((rules == _names['interpret']) & (seated > 0), seated, output)
        output = torch.where(primitive, seated, output)
        value = torch.where(ready & projected(output, ends), output, current)
        return value, (value != current).any()

    if torch.compiler.is_compiling():
        known, _ = torch.while_loop(lambda current, changed: changed.clone(), step, (known, valid.any()))
    else:
        # Specialize the small type table once per node. The eager
        # while_loop interpreter would extract a boolean on every level.
        width = table.shape[-1]
        grid = torch.arange(width, device=rows.device)
        a, b = grid[:, None], grid[None, :]
        def column(x):
            return x[..., None, None]

        choices = table.index_select(0, ids.flatten()).view(*ids.shape, width, width)
        binding = column((rules == _names['bind']) & unary)
        seat = column(seated)
        choices = torch.where(binding, torch.where(seat > 0, seat, a), choices)
        fixed = column(primitive | ((rules == _names['interpret']) & (seated > 0)))
        choices = torch.where(fixed, seat, choices)
        # Column zero is a missing second operand only for unary rules.
        ready = column(valid) & (a > 0) & ((b > 0) | column(unary))
        choices = torch.where(ready & projected(choices, ends), choices, column(known))
        choices = choices.flatten(2)
        # Acyclic paths contain at most N-1 edges. Cycles cannot start.
        right_scale = (~unary).long()
        for _ in range(N - 1):
            index = known.gather(1, left_at) * width + known.gather(1, right_at) * right_scale
            known = choices.gather(2, index.unsqueeze(-1)).squeeze(-1)
    return torch.where(known > 0, (known - 1) % limit, -1), torch.where(
        known > limit, 2, torch.where(known > 0, 1, 0))


def menu(binary, unary, orders, categories, ends):
    """Combine the category and order checks for every forward variant."""
    limit = _inventory_size(ends)
    if not limit:
        return ((binary < 0).expand(*orders[:, :-1].shape, -1),
                (unary < 0).expand(*orders.shape, -1))
    table = tables(limit, len(_contracts), orders.device)[0]
    types = torch.where((orders >= 0) & (categories > 0),
                        orders + 1 + (categories - 1) * limit, 0)
    def candidates(ops, left, right):
        result = table[ops.clamp_min(0), left[..., None], right[..., None]]
        return (ops < 0) | ((result > 0) & projected(result, ends))
    first, second = types[:, :-1], types[:, 1:]
    pairs = candidates(binary, first, second)
    # Binding is applied to the current mention. Its other argument is
    # supplied by ReferenceContext's typed menu rather than another root.
    pairs = torch.where(binary == _names['bind'], (second > 0)[..., None], pairs)
    return pairs, candidates(unary, types, torch.zeros_like(types))


def projected(types, ends):
    """A lift into a zero-sized inventory block is unavailable."""
    limit = _inventory_size(ends)
    if not limit:
        return torch.zeros_like(types, dtype=torch.bool)
    live = ends > torch.nn.functional.pad(ends[:, :-1], (1, 0))
    return live.gather(1, ((types - 1) % limit).flatten(1)).reshape_as(types)


def reverse_menu(state, rule_ids):
    """Inverse image of the declared forward relation at this root."""
    from Memory import STMChunks as C
    order, category = tree_types(state)
    root = C.root(state).clamp_min(0)[:, None]
    ends = state[C.BLOCK_ENDS]
    limit = _inventory_size(ends)
    table = tables(limit, len(_contracts), order.device)[0]
    target = order.gather(1, root) + 1 + limit * (category.gather(1, root) - 1)
    outputs = table.index_select(0, rule_ids.clamp_min(0))
    types = torch.arange(outputs.shape[1], device=order.device)[None].expand(len(root), -1)
    live = (types == 0) | projected(types, ends)
    match = (outputs[None] == target[..., None, None]) & (target[..., None, None] > 0)
    valid = match & live[:, None, :, None] & live[:, None, None, :]
    return (rule_ids < 0) | valid.any((-1, -2))

def permits(state, rules, first, second, binding):
    """Recheck externally supplied applications before reserving a node."""
    from Memory import STMChunks as C
    ends = state[C.BLOCK_ENDS]
    limit = _inventory_size(ends)
    if not limit:
        return rules == -1
    order, category = tree_types(state)
    types = torch.where(order >= 0, order + 1 + (category - 1) * limit, 0)
    left = types.gather(1, first.clamp_min(0)[:, None])[:, 0]
    right = types.gather(1, second.clamp_min(0)[:, None])[:, 0]
    table = tables(limit, len(_contracts), types.device)[0]
    result = table[rules.clamp(0, len(_contracts)-1), left, torch.where(second >= 0, right, 0)]
    legal = (result > 0) & projected(result[:, None], ends)[:, 0]
    legal = legal & ((second < 0) | (right > 0))
    legal = legal | (binding & (rules == _names['bind']) & (left > 0))
    return (rules == -1) | ((rules >= 0) & (rules < len(_contracts)) & legal)
