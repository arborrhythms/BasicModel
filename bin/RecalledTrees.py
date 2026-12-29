"""The host boundary between named LTM occurrences and the functional STM tree.

A node's durable syntax uses names, never the row numbers into which compaction
happens to pack them. A recall resolves the entire selection before reserving
any live handle. Only the working projections are mutable.
"""
from collections import Counter
from dataclasses import dataclass
import weakref

import torch

from architecture import WHERE_WIRES

SCHEMA = 1
# Each structure is identified by its own occurrence. Ordinary idea rows have
# no tree record. The two operand names agree with the positioned part links.
PRESENT, OPERATOR, RULE, CONCEPT, LEFT, RIGHT, IDENTITY, HEAD0, HEAD1, REF0, VALUE0, REF1, VALUE1 = range(13)
LINKS = 13
BANDS = 2 + WHERE_WIRES + 4


@dataclass(frozen=True)
class Reading:
    row: int
    seat: int
    order: int
    category: str
    has_rel: bool
    open_roles: int
    children: tuple
    operator: int
    rule: int

    @property
    def s0(self):
        return not self.has_rel and not self.open_roles


def describe(clause, slot, owner):
    """Resolve a physical input seat *before* it can ever change ownership."""
    def scalar(key):
        return int(clause[key][slot]) if key in clause else -1

    seat = scalar('rows')
    symbol = owner.concept_id_at_row(seat) if owner is not None and seat >= 0 else None
    heads = clause['heads'][slot].tolist() if 'heads' in clause else (0, 0)
    refs = clause['refs'][slot].reshape(-1).tolist() if 'refs' in clause else (0, 0, 0, 0)
    return (1, scalar('operator'), scalar('rule'), -1 if symbol is None else int(symbol),
            -1, -1, scalar('identity'), *heads, *refs)


def _read(owner, row, record, children, parts):
    """One rule for admission, cold reload and recall."""
    from OrderContract import catalog, rule_name
    symbol, op, rule = record[CONCEPT], record[OPERATOR], record[RULE]
    seat = -1
    if symbol >= 0:
        seats = owner.concept_rows_for_ids((symbol,)) if owner is not None else ()
        if not seats:
            raise ValueError('unseated concept in tree')
        seat, = seats
    if not children:
        if seat < 0 or op >= 0 or rule >= 0:
            raise ValueError('unresolved primitive or missing operands')
        result = Reading(row, seat, owner._row_order(seat), 'IDEA', False, 0, (), op, rule)
    else:
        contract = catalog().get(rule_name(rule)) if rule >= 0 else None
        if contract is None or contract.arity != len(children) or op < 0:
            raise ValueError('unresolved tree operator')
        category = contract.category(tuple(part.category for part in parts))
        order = contract.result(tuple(part.order for part in parts), len(owner._order_caps()))
        if category is None or order < 0 or (seat >= 0 and order != owner._row_order(seat)):
            raise ValueError('invalid tree operand type or result order')
        open_roles = contract.open_roles
        for i, part in enumerate(parts):
            if i == 1 and rule_name(rule) == 'modifier' and rule_name(part.rule) == 'pending':
                continue
            open_roles += part.open_roles
        result = Reading(row, seat, order, category,
                         category == 'REL' or any(p.has_rel for p in parts),
                         open_roles, children, op, rule)
    return result


def validate_admission(made, roots, owner):
    # A legacy untyped record has no named operator. Never certify it by
    # guessing an order. Only the ordinary inventory may seat its primitives.
    if owner is None or not any(meta[RULE] >= 0 for _, _, meta, _, _ in made):
        return
    readings = []
    for row, (_, _, meta, children, _) in enumerate(made):
        parts = tuple(readings[child] for child in children)
        readings.append(_read(owner, row, meta, tuple(children), parts))
    if any(readings[root].open_roles for root in roots):
        raise ValueError('open tree cannot be stored')


def resolve(store, names, owner, *, verify_edges=True):
    """Bottom-up structural lookup. No incidental associations enter this walk."""
    from Memory import OCCURRENCE, SYMBOL
    memo = {}
    pending = [(int(name), False) for name in reversed(names)]
    visiting = set()
    while pending:
        name, leaving = pending.pop()
        if name in memo:
            continue
        row = store.index_of_row(name)
        if row is None:
            raise ValueError('unavailable tree occurrence')
        record = store.tree_links[row].tolist()
        op, rule, symbol = record[OPERATOR:CONCEPT+1]
        if record[PRESENT] < 0:
            raise ValueError('unresolved legacy tree')
        if not record[PRESENT]:
            kind, symbol = store._occupied_referents()[2][row]
            if kind == OCCURRENCE:
                if leaving:
                    memo[name] = memo[symbol]
                    visiting.remove(name)
                    continue
                if name in visiting:
                    raise ValueError('cyclic occurrence reference')
                visiting.add(name)
                pending.extend(((name, True), (symbol, False)))
                continue
            if kind != SYMBOL:
                raise ValueError('unresolved legacy tree')
            op = rule = -1
            children = ()
        else:
            children = tuple(child for child in record[LEFT:RIGHT+1] if child >= 0)
            if record[LEFT] < 0 <= record[RIGHT]:
                raise ValueError('missing first operand')
            for loc in (REF0, REF1):
                kind, value = record[loc:loc+2]
                if kind == OCCURRENCE and store.index_of_row(value) is None:
                    raise ValueError('dangling occurrence binding')
                if kind == SYMBOL and (owner is None or not owner.concept_rows_for_ids((value,))):
                    raise ValueError('dangling concept binding')
        if not leaving:
            if name in visiting:
                raise ValueError('cyclic structural operands')
            visiting.add(name)
            pending.append((name, True))
            pending.extend((child, False) for child in reversed(children))
            continue
        visiting.remove(name)
        if verify_edges and children:
            actual = store.operands_of(row)
            expected = tuple(store.index_of_row(child) for child in children)
            if actual != expected + (None,) * (2 - len(expected)):
                raise ValueError('inconsistent ordered operand links')
        if not record[PRESENT]:
            record[CONCEPT], record[OPERATOR], record[RULE] = symbol, op, rule
        result = _read(owner, row, record, children, tuple(memo[child] for child in children))
        memo[name] = result
    return memo


def referenced(state, store):
    """Reference counts include both local parent edges and roots."""
    from Memory import ParseFrontier as C, OCCURRENCE
    from TemporaryPools import BindSymbolLinks
    refs = BindSymbolLinks.tree_references(C.vine(state), state[C.CHILDREN])
    held = state[C.REFS]
    flags = (held[..., 0] == OCCURRENCE) & (refs[..., None] > 0)
    counts = Counter()
    for name, uses in zip(held[..., 1][flags].tolist(), refs[..., None].expand_as(flags)[flags].tolist()):
        if store.index_of_row(name) is not None:
            counts[name] += uses
    return counts


def sync(mtm, state, store):
    """Call once at publication, never while considering a speculative branch."""
    pins = referenced(state, store)
    if len(pins) > mtm.capacity:
        raise OverflowError('insufficient MTM occurrence capacity')
    mtm._tree_pins = pins
    mtm._tree_store = weakref.ref(store)
    if '_tree_holders' not in store.__dict__:
        store._tree_holders = weakref.WeakSet()
    store._tree_holders.add(mtm)


def protected(store):
    return {name for holder in store.__dict__.get('_tree_holders', ())
            if holder.__dict__.get('_tree_store') is not None and holder._tree_store() is store
            for name in holder._tree_pins}


def install(store, state, mtm, *, stream=0, occurrences=None, query=None, top_k=1, owner=None):
    """Select by normal intension ranking, or by an already-ranked sequence of names.

    A sequence is one transaction. Return the untouched incoming state on
    capacity refusal. Corrupt references are errors, also without publication.
    """
    from Memory import ParseFrontier as C, OCCURRENCE
    if not 0 <= stream < len(state[C.ROOTS]):
        raise IndexError('unknown STM stream')
    if (occurrences is None) == (query is None):
        raise ValueError('supply either ranked occurrences or one query')
    if query is not None:
        if torch.as_tensor(query).ndim != 1:
            raise ValueError('one intension query per stream')
        _, rows = store.recall_intension(query, top_k=top_k)
        occurrences = [store.row_name(i) for i in rows.tolist() if i >= 0]
    def name_of(item):
        if isinstance(item, tuple):
            if len(item) != 3 or item[:2] != ('ltm', store.address_domain):
                raise ValueError('foreign tree occurrence')
            item = item[2]
        return int(item)
    names = tuple(dict.fromkeys(name_of(item) for item in occurrences))
    if not names:
        return state
    if state[C.BUFFER].shape[-1] != store.nDim:
        raise ValueError('incompatible STM and LTM widths')
    owner = owner if owner is not None else store.owner()
    nodes = resolve(store, names, owner)
    if any(nodes[name].open_roles for name in names):
        raise ValueError('open tree cannot be recalled')
    roots = C.vine(state)
    old = [v for v in roots[stream].tolist() if v >= 0]
    held = C.held(state)[stream]
    free = (~held).nonzero().flatten().tolist()
    assigned = {}
    for index, ref in enumerate(state[C.REFS][stream, :, 0].tolist()):
        if ref[0] == OCCURRENCE and bool(held[index]) and ref[1] in nodes:
            # A local unary extension may inherit the child's binding,
            # but it is a different node and must not replace the handle.
            if int(state[C.OPERATOR][stream, index]) == nodes[ref[1]].operator:
                assigned.setdefault(ref[1], index)
    missing = [name for name in nodes if name not in assigned]
    if len(missing) > len(free):
        return state
    assigned.update(zip(missing, free))
    wanted = [assigned[name] for name in names]
    new = [node for node in old if node not in wanted] + wanted
    if len(new) > C.entries(state):
        return state
    if not missing and old == new:
        return state
    result = [member.clone() for member in state]
    for name in missing:
        value = nodes[name]
        row, slot = value.row, assigned[name]
        meta = store.tree_links[row].tolist()
        at = stream, slot
        for field, tensor in enumerate(result):
            if field not in C._ROW_FIELDS:
                tensor[at].fill_(-1 if field in C._MINUS else 0)
        result[C.BUFFER][at] = store.slots[row].detach()
        from Intensions import positive
        result[C.INTENSION][at] = positive(store.slots[row].detach()).packed()
        result[C.ROWS][at] = value.seat
        result[C.NAMED][at] = int(value.seat >= 0)
        result[C.RULE][at] = value.rule
        result[C.OPERATOR][at] = value.operator
        result[C.ACTIVATIONS][at] = 1.
        result[C.RECENCY][at] = 1.
        result[C.READ][at] = state[C.READ][stream].amax() + 1
        result[C.REFS][at][0] = roots.new_tensor((OCCURRENCE, name))
        if meta[PRESENT]:
            result[C.IDENTITY][at] = meta[IDENTITY]
            result[C.HEADS][at] = roots.new_tensor(meta[HEAD0:HEAD1+1])
            loc = REF0 if meta[REF0] else REF1
            result[C.REFS][at][1] = roots.new_tensor(meta[loc:loc+2])
            bands = store.tree_bands[row]
            result[C.TRUTH][at] = bands[:2]
            result[C.WHERE][at] = bands[2:-4]
            result[C.WHEN][at] = bands[-4:]
        else:
            result[C.TRUTH][at] = store.evidence[row]
            result[C.WHEN][at] = store.time[row]
        for position, child in enumerate(value.children):
            result[C.CHILDREN][at][position] = assigned[child]
    updated = roots.clone()
    updated[stream, :len(new)] = roots.new_tensor(new)
    result = C.with_roots(tuple(result), updated)
    try:
        sync(mtm, result, store)
    except OverflowError:
        return state
    if hasattr(store, 'ltm_settled'):
        from IdentityCredit import settle_birth
        settle_birth(store, [store.index_of_row(name) for name in names], used=True)
    return result
