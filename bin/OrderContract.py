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
    constraint: str | None = None

    @classmethod
    def parse(cls, name, sentence, expression, open_roles=0, constraint=None):
        """The numeric output of R is only a compatibility index for the tree."""
        sentence = tuple('REL' if x == 'R' else x for x in sentence)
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
        if constraint is not None:
            match = re.fullmatch(r'\s*([a-z]\w*)\s*(<=|>=)\s*([a-z]\w*|[0-9]+)\s*', constraint)
            if not match or match[1] not in inputs or not (match[3].isdecimal() or match[3] in inputs):
                raise ValueError(f'invalid order constraint for {name}: {constraint}')
            constraint = ''.join(match.groups())
        return cls(name, sentence, inputs, source, delta, int(open_roles), constraint)

    @property
    def arity(self):
        return len(self.variables)

    def category(self, categories):
        if len(categories) != self.arity or any(
                cat not in ('IDEA', 'REL') or expected not in ('S', 'NODE', cat)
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
        if self.name == 'verb':
            valid = valid & (operands[0] >= 1)
        if self.constraint:
            left, op, right = self.constraint.partition('<=' if '<=' in self.constraint else '>=')
            a = operands[self.variables.index(left)]
            b = int(right) if right.isdecimal() else operands[self.variables.index(right)]
            valid = valid & ((a <= b) if op == '<=' else (a >= b))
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

    def semantic_type(self, operands, categories, limit=None):
        """Public type of a checked application. R has no grammatical order."""
        category = self.category(tuple('REL' if c == 'R' else c for c in categories))
        index = self.result(operands, limit)
        if index < 0 or category is None:
            return None
        return ('R', None) if category == 'REL' else ('S', index)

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
        yield Contract.parse(name, (*args.split(), result), rule.attrib['orders'], rule.get('openRoles', 0),
                             rule.get('constraint'))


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


# Compatibility accessors for callers without explicit contract inputs.
# Even single tensors can generate guards in the wrong module. GraphTree
# binds attachment_tables eagerly and never traces these accessors.
@torch.compiler.assume_constant_result
def _type_table(limit, revision, device):
    return _tables(limit, revision, device)[0]


@torch.compiler.assume_constant_result
def _order_table(limit, revision, device):
    return _tables(limit, revision, device)[1]


def tables(limit, revision, device):
    return _type_table(limit, revision, device), _order_table(limit, revision, device)


def attachment_tables(ends):
    """Bind the complete contract outside the compiled attachment frame."""
    revision = len(_contracts)
    return (*_tables(ends.size(1), revision, ends.device), _sources(revision, ends.device),
            node_inputs(revision, ends.device))


@torch.compiler.assume_constant_result
@lru_cache(maxsize=32)
def node_inputs(revision, device):
    return torch.tensor([tuple(x == 'NODE' for x in c.sentence[:-1]) +
                         (False,) * (2-c.arity) for c in _contracts[:revision]],
                        dtype=torch.bool, device=device)


@torch.compiler.assume_constant_result
@lru_cache(maxsize=32)
def truth_actions(revision, device):
    from FieldLogic import TRUTH_ACTION
    return torch.tensor([TRUTH_ACTION.get(c.name, 0) for c in _contracts[:revision]],
                        dtype=torch.long, device=device)


def state_action(rules):
    actions = truth_actions(len(_contracts), rules.device)
    return torch.where(rules >= 0, actions[rules.clamp(0, len(actions)-1)], 0)


def derive(rule_ids, left, right, limit, *, contracts=None):
    """Parallel applications of already category-checked operands."""
    table = contracts[1] if contracts is not None else _order_table(limit, len(_contracts), rule_ids.device)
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
    from Memory import ParseFrontier as C
    from HostReads import free
    # Large reserved STM pools often hold a tree just a few levels deep.
    # The local CPU reader can stop at its exact fixed point. A captured
    # or accelerator round retains the bounded path algorithm.
    shallow = free(state[C.ROWS]) and state[C.ROWS].size(1) >= 32
    if torch.compiler.is_compiling() or torch.is_inference_mode_enabled():
        return _resolve_tree_types(state, by_level=shallow)
    columns = (state[C.ROWS], state[C.BLOCK_ENDS], state[C.CHILDREN],
               state[C.OPERATOR], state[C.RULE])
    if any(t.is_inference() for t in columns):
        return _resolve_tree_types(state, by_level=shallow)
    # Node values and activations can change independently of topology.
    # Weak references prevent this single-entry cache from pinning a tree.
    stamp = (len(_contracts), *(t._version for t in columns))
    previous = getattr(_last_read, 'entry', None)
    if previous is not None and previous[0] == stamp and all(
            ref() is t for ref, t in zip(previous[1], columns)):
        return tuple(t.clone() for t in previous[2])
    result = _resolve_tree_types(state, by_level=shallow)
    _last_read.entry = stamp, tuple(map(weakref.ref, columns)), tuple(t.clone() for t in result)
    return result


@lru_cache(maxsize=32)
def _sources(revision, device):
    """Where each rule's result comes from, as columns over the contracts:
    whether the left and the right operand supply its order, the change of
    that order, its literal order (-1 none), the operand that supplies its
    category (-1 none) and its literal category."""
    rows = []
    for contract in _contracts[:revision]:
        out = contract.sentence[-1]
        supplied = int(out[1]) - 1 if out in ('I1', 'I2') else -1
        rows.append((contract.source in (0, -2), contract.source in (1, -2),
                     0 if contract.source == -1 else contract.delta,
                     contract.delta if contract.source == -1 else -1,
                     supplied, 2 if out == 'REL' else 1))
    return torch.tensor(rows, dtype=torch.long, device=device)


@torch.compiler.assume_constant_result
def sources(revision, device):
    return _sources(revision, device)


def _level(weights, bits):
    """The exponent of the largest term of a sum of fewer than ``2**(bits-1)``
    powers of ``2**bits``; minus infinity for an empty sum."""
    return ((weights.log2() + .5) / bits).floor()


def _longest(links, change, supplies, bits, limit):
    """Every path of the forest, by squaring.

    Returns ``[B, N, N]`` reachability over all ``links`` and, over the
    links that supply an order, the greatest total ``change`` of a path as
    the exponent of ``2**bits``. A sum of such powers is led by its largest,
    so one ordinary product is one step of (max, +), and keeping just the
    exponent afterwards keeps it exact.
    """
    B, N = links.shape[:2]
    unit = torch.eye(N, device=links.device)
    at = torch.where(links >= 0, links, N)
    def edges(weight):
        table = torch.zeros((B, N, N + 1), device=links.device)
        return torch.maximum(table.scatter_reduce(2, at, weight, reduce='amax')[..., :N], unit)
    paths = torch.cat((edges((links >= 0).float()),
                       edges(torch.where(supplies, torch.exp2(bits * change.float())[..., None], 0.))))
    for _ in range(max(0, N - 2).bit_length()):
        paths = torch.exp2(bits * _level(paths @ paths, bits).clamp_max(limit))
    return paths.chunk(2)


@torch.compiler.nested_compile_region
def _propagate(known, choices, left_at, right_at, width, steps):
    for _ in range(steps):
        index = torch.add(known.gather(1, right_at), known.gather(1, left_at), alpha=width)
        known = choices.gather(2, index.unsqueeze(-1)).squeeze(-1)
    return known


def _by_level(known, choices, left_at, right_at, width):
    """The reference: one read of the operands and the tables per level."""
    N = known.shape[1]
    # Acyclic paths contain at most N-1 edges. Cycles cannot start.
    # Reuse a small compiled region instead of generating a different
    # kernel for each node. Rounding up is exact at the fixed point.
    if torch.compiler.is_compiling():
        for _ in range((N + 6) // 8):
            known = _propagate(known, choices, left_at, right_at, width, 8)
        return known
    from HostReads import free
    if free(known):
        for _ in range(N - 1):
            updated = _propagate(known, choices, left_at, right_at, width, 1)
            if torch.equal(known, updated):
                break
            known = updated
        return known
    return _propagate(known, choices, left_at, right_at, width, N - 1)


def _forest_orders(links, supplies, delta, literal, reach):
    """Supplied order on a parse forest with one parent per occurrence.

    Jump to the highest ancestor still taking its order from this child.
    Two related nodes share an order path exactly when their jumps end
    together. The difference of the two path sums gives the intervening
    order change, including after a swap of the two operand roles.
    """
    b, n = literal.shape
    ids = torch.arange(n, device=links.device)[None].expand(b, -1)
    parent = ids.new_full((b, n+1), -1)
    dest = torch.where(supplies & (links >= 0), links, n)
    parent = parent.scatter_reduce(1, dest.flatten(1),
        ids.repeat_interleave(2, dim=1), reduce='amax')[:, :n]
    jump = torch.where(parent >= 0, parent, ids)
    distance = torch.where(parent >= 0, delta.gather(1, jump), 0)
    for _ in range(max(0, n-2).bit_length()):
        distance = distance + distance.gather(1, jump)
        jump = jump.gather(1, jump)
    allowed = reach & (jump[:, :, None] == jump[:, None, :]) & (literal[:, None] >= 0)
    supplied = (distance + literal)[:, None, :] - distance[:, :, None]
    return torch.where(allowed, supplied, -n-1).amax(2)


def _by_path(choices, left_at, right_at, width, *, limit, bits, links, rules, constant,
             with_reach=False, forest=None, contracts=None):
    """The same fixed point with work logarithmic in the number of nodes.

    Each node's type is first proposed from the leaves that supply its order
    and category, as if every application below it were legal. A proposal
    stands when the rule's own table gives it from the operands' proposals,
    here and at every node below, and no path returns to a node below it. By
    induction from the leaves those are exactly the typed nodes, however the
    proposals were made. Any other node is unknown.
    """
    # Half precision cannot hold the range of these weights. bf16 can,
    # but leaves less room for the rounding of a sum.
    with torch.autocast(device_type=rules.device.type, enabled=False):
        source = contracts[2] if contracts is not None else sources(len(_contracts), rules.device)
        supply = source[rules]
        inner = constant < 0
        supplies = (supply[..., :2] > 0) & inner[..., None]
        # A leaf carries its type, and a literal order is a leaf of its own.
        literal = torch.where(inner, supply[..., 3], (constant - 1) % limit)
        if forest is None:
            reach, longest = _longest(links, supply[..., 2], supplies, bits, limit)
            leaf = torch.where((literal >= 0) & (constant != 0), torch.exp2(bits * literal.float()), 0.)
            order = _level((longest @ leaf[..., None])[..., 0], bits)
        else:
            reach = forest
            order = _forest_orders(links, supplies, supply[..., 2],
                                   torch.where(constant != 0, literal, -1), reach)
        # Categories follow at most one operand each: jump along them.
        category = torch.where(inner, supply[..., 5], torch.where(constant > limit, 2, 1))
        own = torch.arange(rules.shape[1], device=rules.device)[None].expand_as(rules)
        at = torch.where(inner & (supply[..., 4] == 0), left_at,
                         torch.where(inner & (supply[..., 4] == 1), right_at, own))
        for _ in range(max(0, rules.shape[1] - 2).bit_length()):
            at = at.gather(1, at)
        category = category.gather(1, at)
        proposed = torch.where((order >= 0) & (order < limit),
                               order.clamp(0, limit - 1).long() + 1 + limit * (category - 1), 0)
        made = choices.gather(2, torch.add(proposed.gather(1, right_at), proposed.gather(1, left_at),
                                           alpha=width)[..., None])[..., 0]
        returns = ((reach.mT.gather(2, links.clamp_min(0)) > 0) & (links >= 0)).any(-1)
        broken = (made != proposed) | (proposed == 0) | returns
        if forest is None:
            failed = (reach @ broken.to(reach)[..., None])[..., 0] > 0
        else:
            failed = (reach & broken[:, None]).any(2)
        result = torch.where(failed, 0, proposed)
        return (result, reach > 0) if with_reach else result


def _resolve_tree_types(state, *, by_level=False, with_reach=False, forest=None, contracts=None,
                        free_orders=None):
    """Least fixed point of operator signatures over ordered children.

    Resolve leaves first. A shared child is evaluated once per level.
    A structural cycle or missing child cannot bootstrap a positive type.
    """
    from Memory import ParseFrontier as C
    rows, ends, links = state[C.ROWS], state[C.BLOCK_ENDS], state[C.CHILDREN]
    operators, rules = state[C.OPERATOR], state[C.RULE]
    limit = _inventory_size(ends)
    reach = None
    if with_reach and (not limit or by_level or limit * (rows.size(1).bit_length() + 1) > 120):
        from TemporaryPools import BindSymbolLinks
        with torch.autocast(rows.device.type, enabled=False):
            reach = BindSymbolLinks.closure(links).bool()
    if not limit:
        result = torch.full_like(rows, -1), torch.zeros_like(rows)
        return (*result, reach) if with_reach else result
    # A bare, seated operator (no grammar application) has the order of
    # its own seat. This is also how hand-built primitive calls are read.
    seats = torch.where((rows < 0) & (rules < 0), operators, rows)
    rank = (seats[..., None] >= ends[:, None, :]).sum(-1)
    seated = torch.where((seats >= 0) & (rank < limit), rank + 1, 0)
    # A seated identity is a stopping point. Applications must still
    # resolve their operands. A malformed or cyclic graph stays unknown.
    if free_orders is not None:
        # A recalled free leaf carries a checked grammatical order. Never
        # reuse a cached parent type over translated or missing operands.
        free_leaf = (seats < 0) & (free_orders >= 0) & (free_orders < limit)
        seated = torch.where(free_leaf, free_orders + 1, seated)
    known = torch.where((rules == -1) & (links == -1).all(-1), seated, 0)
    primitive = (rules == -1) & (operators >= 0)
    valid_rule = primitive | ((rules >= 0) & (rules < len(_contracts)))
    table = contracts[0] if contracts is not None else _type_table(limit, len(_contracts), rows.device)
    left, right = links.unbind(-1)
    unary = right == -1
    N = rows.shape[1]
    valid = valid_rule & (left >= 0) & (left < N) & (right >= -1) & (right < N)
    ids = rules.clamp(0, len(_contracts)-1)
    left_at, right_at = left.clamp(0, N-1), right.clamp(0, N-1)

    # Precompute each node's finite transfer table. A fixed number of
    # gathers avoids a device predicate at every level under Inductor.
    width = 2 * limit + 1
    grid = torch.arange(width, device=rows.device)
    a, b = grid[:, None], grid[None, :]
    def column(x):
        return x[..., None, None]

    choices = table.index_select(0, ids.flatten()).view(*ids.shape, width, width)
    binding = column((rules == _names['bind']) & unary)
    seat = column(seated)
    choices = torch.where(binding, torch.where(a <= limit, torch.where(seat > 0, seat, a), 0), choices)
    fixed = column(primitive | ((rules == _names['interpret']) & (seated > 0)))
    choices = torch.where(fixed, seat, choices)
    # Column zero is a missing second operand only for unary rules.
    ready = column(valid) & (a > 0) & ((b > 0) | column(unary))
    # Fixed-seat interpretation still requires an intensional operand.
    ready = ready & (~column(rules == _names['interpret']) | (a <= limit))
    choices = torch.where(ready & projected(choices, ends), choices, column(known))
    # A unary rule answers the same whatever its absent operand reads.
    choices = torch.where(column(unary), choices[..., :1], choices).flatten(2)
    bits = N.bit_length() + 1
    if by_level or limit * bits > 120:
        # The exponents of the other form need the range of fp32.
        known = _by_level(known, choices, left_at, right_at, width)
    else:
        # A row with a type of its own, or with none, reads no operand's.
        # An unseated binding passes its operand's type on.
        bound = ((rules == _names['bind']) & unary)
        constant = torch.where(primitive | ((rules == _names['interpret']) & (seated > 0))
                               | (bound & (seated > 0)), seated, torch.where(valid, -1, known))
        known = _by_path(choices, left_at, right_at, width, limit=limit, bits=bits,
                         links=links if with_reach else torch.where(valid[..., None], links, -1),
                         rules=torch.where(bound, _names['symbolize'], ids), constant=constant, with_reach=with_reach,
                         forest=forest, contracts=contracts)
        if with_reach:
            known, reach = known
    result = torch.where(known > 0, (known - 1) % limit, -1), torch.where(
        known > limit, 2, torch.where(known > 0, 1, 0))
    return (*result, reach) if with_reach else result


def menu(binary, unary, orders, categories, ends):
    """Combine the category and order checks for every forward variant."""
    limit = _inventory_size(ends)
    if not limit:
        return ((binary < 0).expand(*orders[:, :-1].shape, -1),
                (unary < 0).expand(*orders.shape, -1))
    table = _type_table(limit, len(_contracts), orders.device)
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
    from Memory import ParseFrontier as C
    order, category = tree_types(state)
    root = C.root(state).clamp_min(0)[:, None]
    ends = state[C.BLOCK_ENDS]
    limit = _inventory_size(ends)
    table = _type_table(limit, len(_contracts), order.device)
    target = order.gather(1, root) + 1 + limit * (category.gather(1, root) - 1)
    outputs = table.index_select(0, rule_ids.clamp_min(0))
    types = torch.arange(outputs.shape[1], device=order.device)[None].expand(len(root), -1)
    live = (types == 0) | projected(types, ends)
    match = (outputs[None] == target[..., None, None]) & (target[..., None, None] > 0)
    valid = match & live[:, None, :, None] & live[:, None, None, :]
    return (rule_ids < 0) | valid.any((-1, -2))

def permits(state, rules, first, second, binding, *, contracts=None):
    """Recheck externally supplied applications before reserving a node."""
    from Memory import ParseFrontier as C
    ends = state[C.BLOCK_ENDS]
    limit = _inventory_size(ends)
    if not limit:
        return rules == -1
    if contracts is not None and len(state) <= C.TYPES:
        order, category = _resolve_tree_types(state, contracts=contracts)
    else:
        order, category = C.types(state)
    types = torch.where(order >= 0, order + 1 + (category - 1) * limit, 0)
    left = types.gather(1, first.clamp_min(0)[:, None])[:, 0]
    right = types.gather(1, second.clamp_min(0)[:, None])[:, 0]
    table = contracts[0] if contracts is not None else _type_table(limit, len(_contracts), types.device)
    result = table[rules.clamp(0, len(_contracts)-1), left, torch.where(second >= 0, right, 0)]
    legal = (result > 0) & projected(result[:, None], ends)[:, 0]
    legal = legal & ((second < 0) | (right > 0))
    legal = legal | (binding & (rules == _names['bind']) & (left > 0) & (left <= limit))
    required = (contracts[3] if contracts is not None else node_inputs(len(_contracts), rules.device))[rules.clamp(0, len(_contracts)-1)]
    # Dictionary rows and preallocated bind identities are defined nodes.
    defined = (state[C.ROWS] >= 0) | (state[C.IDENTITY] >= 0)
    a = defined.gather(1, first.clamp_min(0)[:, None])[:, 0] & (first >= 0)
    b = defined.gather(1, second.clamp_min(0)[:, None])[:, 0] & (second >= 0)
    legal = legal & (~required[:, 0] | a) & (~required[:, 1] | b)
    return (rules == -1) | ((rules >= 0) & (rules < len(_contracts)) & legal)
