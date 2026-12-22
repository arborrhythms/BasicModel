"""Snapshot scheduling and allocation for parallel WFF construction."""
from typing import NamedTuple
import torch
from Memory import STMChunks as C, OCCURRENCE, SYMBOL, RELATION
import UnaryHistory


class Edits(NamedTuple):
    unary: torch.Tensor       # newest first, local rule or -1
    targets: torch.Tensor     # physical IDs, before any write
    understand: torch.Tensor


def plan(model, chooser, tree, lang, scores, idle, enabled, binary, availability, active):
    """Each eligible root gets an independent unary choice from the same menu."""
    language = model.languageSpace
    scope = language.clause_scope
    roots = C.stack_indices(tree)
    indices = roots.clamp_min(0)
    top = roots[:, 0]
    query = language.rule_names.index('understand')
    margin = scores[:, query] - idle[:, 0]
    if chooser.training and chooser.temperature > 0:
        noise = torch.empty_like(margin).uniform_()
        margin = margin + chooser.temperature * torch.logit(noise, eps=torch.finfo(noise.dtype).eps)
    reading = active & language.rule_available[query] & (margin >= 0)
    composite = C.gather(tree[C.CHILDREN], indices[:, 0])[:, 0] >= 0
    if len(tree) > C.READY:
        composite &= ~C.gather(tree[C.READY], indices[:, 0])
    target = torch.where(reading & composite, top, -1)
    if not chooser.r_apply:
        return Edits(torch.full_like(roots, -1), roots, target)
    rule = binary.clamp(0, chooser.r_reduce-1)
    reserved = torch.where(binary < 0, 0, torch.where(chooser._bind_rules[rule], 1, 2))
    position = torch.arange(roots.size(1), device=roots.device)
    eligible = active[:, None] & (roots >= 0) & (position >= reserved[:, None])
    # Swap can target any existing pair, including an older root.
    eligible &= ~((binary >= 0) & chooser._pair_rewrite_rules[rule])[:, None]
    flags = lang[17][:, :roots.size(1), 0]
    leaf = C.gather(tree[C.HEADS], indices)[..., 0] == OCCURRENCE
    forced = bool(getattr(model._concept_owner().interpret, 'mandatory', True))
    reading = scope.unary_interpret
    symbolized = (flags & scope.SYMBOLIZED_LEAF) != 0
    interpreted = (flags & scope.INTERPRETED_LEAF) != 0
    legal = torch.where(reading == 2, (leaf & (not forced))[..., None],
                        torch.where(reading == 1, (symbolized & (not forced))[..., None], True))
    local = torch.arange(chooser.r_apply, device=roots.device)
    legal &= (local != scope.sign_index) | ((leaf & forced) | interpreted)[..., None]
    legal &= (UnaryHistory.last(lang[22][:, :roots.size(1)])[..., None] != local)
    category = 1 + ((flags & scope.JUDGMENT) != 0).long()
    required = scope.unary[:, 6]
    legal &= (required == 0) | (required == category[..., None])
    if getattr(language, '_typed_orders', False):
        from OrderContract import menu
        order, cat = C.types(tree)
        _, typed = menu(language._binary_contracts, language._unary_contracts,
                        order.gather(1, indices), cat.gather(1, indices), tree[C.BLOCK_ENDS])
        legal &= typed
    legal &= availability[:, None, chooser.r_reduce:]
    logits = scores.index_select(1, chooser._rule_menu_columns[chooser.r_reduce:])
    # Per-address fit in the same lexical space as the operator concepts.
    op = language.operator_concept(torch.full_like(local, 2), local)
    owner = model._concept_owner()
    rows = owner._concept_allocator.layer(0).concept_rows(op)
    code = owner.similarity_codebook.W[rows.clamp_min(0)]
    values = C.gather(tree[C.BUFFER], indices)
    width = min(code.size(-1), values.size(-1))
    with torch.autocast(values.device.type, enabled=False):
        fit = values[..., :width].float() @ code[:, :width].float().T / width
    logits = logits[:, None] + torch.where(rows >= 0, fit, 0.)
    best, chosen = logits.masked_fill(~legal, -torch.inf).max(-1)
    requested = eligible & (best > idle[:, :1])
    # Intake and binary have priority over unary node allocation.
    free = (~C.held(tree)).long().sum(1) - (binary >= 0).long() - enabled.long()
    take = requested & (requested.long().cumsum(1) <= free[:, None])
    target = torch.where((binary >= 0) & chooser._pair_rewrite_rules[rule], -1, target)
    return Edits(torch.where(take, chosen, -1), roots, target)


def reserve(tree, rule, push, swaps):
    """Atomic admission for a reduction plus leaf, before any tree write."""
    allocating = (rule >= 0) & ~swaps
    free = (~C.held(tree)).sum(1)
    accepted = free >= allocating.long() + push.long()
    return torch.where(accepted, rule, -1), push & accepted, ~accepted


def replace(grammar, tree, lang):
    return (*grammar[:2], (tree, tuple(lang), grammar[2][2]), *grammar[3:])


def write_many(bank, addresses, values, live):
    """Distinct destinations, including disabled lanes (never alias slot zero)."""
    tail = bank.shape[2:]
    expand = (1,) * len(tail)
    ix = addresses.reshape(*addresses.shape, *expand).expand(-1, -1, *tail)
    old = bank.gather(1, ix)
    return bank.scatter(1, ix, torch.where(live.reshape(*live.shape, *expand), values.to(bank), old))


def wrap(model, grammar, edits):
    """Install all disjoint unary parents without serially re-reading a changed stack."""
    from HostReads import free
    if free(edits.unary) and not (edits.unary >= 0).any():
        return grammar
    tree, columns, _ = grammar[2]
    language = model.languageSpace
    scope = language.clause_scope
    local = edits.unary.clamp_min(0)
    b, k = local.shape
    ids = edits.targets.clamp_min(0)
    free, dest = (~C.held(tree)).long().topk(k, dim=1)
    take = (edits.unary >= 0) & free.bool() & (edits.targets == C.stack_indices(tree))
    op = language.operator_concept(torch.full_like(local, 2), local)
    row = model._concept_owner()._concept_allocator.layer(0).concept_rows(op.flatten()).view(b, k)
    rules = language._unary_contracts[local] if language._typed_orders else torch.full_like(ids, -1)
    children = torch.stack((ids, torch.full_like(ids, -1)), -1)
    # Each physical unary node owns a separate relation record after the
    # binary journal. Its operand refers to the immutable old head.
    lang = list(columns)
    pair = lang[25].size(1) - tree[C.ROWS].size(1) + dest
    record = torch.stack((torch.stack((torch.full_like(op, SYMBOL), op), -1),
                          C.gather(tree[C.HEADS], ids)), -2)
    lang[25] = write_many(lang[25], pair, record, take)
    changed = {C.CHILDREN: children, C.OPERATOR: op, C.ROWS: row, C.RULE: rules,
               C.HEADS: torch.stack((torch.full_like(ids, RELATION), pair), -1),
               C.REMEMBERED: torch.zeros_like(ids)}
    out = list(tree)
    for field, bank in enumerate(tree):
        if field not in C._ROW_FIELDS:
            value = changed[field] if field in changed else C.gather(bank, ids)
            out[field] = write_many(bank, dest, value, take)
    positions = (tree[C.DEPTH][:, None] - 1 - torch.arange(k, device=ids.device)) % k
    out[C.ROOTS] = write_many(tree[C.ROOTS], positions, dest, take)
    # Treat each addressed scope row as a separate one-root clause.
    state = lang[17]
    sub = state[:, :k].reshape(b*k, 1, -1)
    flat = local.flatten()
    result, _ = scope._apply_core(sub, scope.binary, scope.unary, scope.binary_determined,
        scope.unary_determined, scope.unary_interpret, scope.binary_same_reference,
        take.flatten(), torch.full_like(flat, 2), flat, torch.zeros_like(flat),
        torch.ones_like(flat), pair.flatten())
    lang[17] = torch.cat((result.view(b, k, -1), state[:, k:]), 1)
    history = lang[22][:, :k]
    lang[22] = torch.cat((torch.where(take, UnaryHistory.applied(history, local), history),
                          lang[22][:, k:]), 1)
    return replace(grammar, tuple(out), lang)


def spill(grammar, push):
    """Oldest visible root leaves the window only for a committed intake.
    Restore in reverse spill order when a reduction creates space.
    """
    tree, columns, _ = grammar[2]
    roots = tree[C.ROOTS]
    bank = tree[C.RESERVED]
    depth = tree[C.DEPTH]
    used = (bank >= 0).sum(1)
    save = push & (depth == roots.size(1))
    load = ~push & (depth < roots.size(1)) & (used > 0)
    oldest = bank.gather(1, (used-1).clamp_min(0)[:, None])
    restored = torch.cat((oldest, roots[:, :-1]), 1)
    shifted = torch.cat((roots[:, 1:], torch.full_like(oldest, -1)), 1)
    out = list(tree)
    out[C.ROOTS] = torch.where(save[:, None], shifted, torch.where(load[:, None], restored, roots))
    out[C.DEPTH] = depth + load.long() - save.long()
    bank = C.write(bank, used, roots[:, 0], save)
    out[C.RESERVED] = C.write(bank, used-1, torch.full_like(used, -1), load)
    lang = list(columns)
    saved = []
    for i, store in zip((17, 22, 24), grammar[4]):
        value = lang[i]
        last = C.gather(store, (used-1).clamp_min(0))
        store = C.write(store, used, value[:, roots.size(1)-1], save)
        saved.append(store)
        lang[i] = C.write(value, depth, last, load)
    return replace((*grammar[:4], tuple(saved), *grammar[5:]), tuple(out), lang)


class Syntax(NamedTuple):
    """Read-only sentence IR. All tensors are borrowed from one functional version."""
    tree: tuple
    generation: torch.Tensor
    orders: torch.Tensor
    well_formed: torch.Tensor
    reach: torch.Tensor | None = None


def snapshot(tree, clause, generation, mandatory, cues):
    """No execution, reservation, cache write or semantic projection."""
    from ClauseScope import ClauseScope
    orders = C.orders(tree)
    root = C.at(tree)
    single = (tree[C.DEPTH] == 1) & (tree[C.RESERVED] < 0).all(1)
    typed = C.gather(orders, root.clamp_min(0)) >= 0
    # For a single valid root every held node must belong to it.
    # Compilation checks reachability separately for external snapshots.
    closed = single & typed & C.closed(tree, under=C.held(tree), **cues)
    if not mandatory:
        flags = clause[:, 0, 0]
        closed &= (flags & (ClauseScope.SYMBOLIZED_LEAF | ClauseScope.UNINTERPRETED_LEAF)) == 0
    return Syntax(tree, generation, orders, closed, tree[C.REACH] if len(tree) > C.REACH else None)


def refresh(grammar):
    """Freeze one post-edit type table until the following round commits."""
    tree, lang, _ = grammar[2]
    forest = None
    if len(tree) > C.REACH:
        # Each new parent takes only old roots. A swap permutes siblings
        # without changing reachability. Occurrences never have two owners.
        prior = tree[C.REACH]
        left, right = tree[C.CHILDREN].unbind(-1)
        forest = torch.eye(left.size(1), device=left.device, dtype=torch.bool)[None]
        for child in (left, right):
            forest = forest | ((child >= 0)[..., None] & C.gather(prior, child.clamp_min(0)))
    tree = tuple(tree[:C.TYPES])
    from OrderContract import _resolve_tree_types
    order, category, reach = _resolve_tree_types(tree, with_reach=True, forest=forest)
    return replace(grammar, (*tree, torch.stack((order, category), -1), reach), lang)


def start(grammar):
    tree, columns, _ = grammar[2]
    b, n = tree[C.ROWS].shape
    tree = list(tree)
    tree[C.RESERVED] = torch.full_like(tree[C.ROWS], -1)
    lang = list(columns)
    lang[25] = torch.cat((lang[25], lang[25].new_zeros(b, n, *lang[25].shape[2:])), 1)
    spill = tuple(lang[i].new_zeros(b, n, *lang[i].shape[2:]) for i in (17, 22, 24))
    return refresh(replace((*grammar[:4], spill, *grammar[5:]), tuple(tree), lang))


def reset(tree, spill, mask):
    tree = list(C._initialize_nodes(tree, mask[:, None].expand_as(tree[C.ROWS])))
    tree[C.RESERVED] = torch.where(mask[:, None], -1, tree[C.RESERVED])
    if len(tree) > C.TYPES:
        tree[C.REACH] = torch.where(mask[:, None, None],
            torch.eye(tree[C.ROWS].size(1), device=mask.device, dtype=torch.bool), tree[C.REACH])
        tree[C.TYPES] = torch.where(mask[:, None, None], -1, tree[C.TYPES])
    roots = torch.where(mask[:, None], -1, tree[C.ROOTS])
    return C.with_roots(tree, roots), spill


def finish(grammar):
    tree, lang, _ = grammar[2]
    out = list(tree)
    out[C.RESERVED] = tree[C.RESERVED][:, :0]
    return replace(grammar, tuple(out[:C.TYPES]), lang)


def credit(language, chooser, tape, cursor, features, chosen, cost, episode,
           active, stroke, unit, pushing, edits, grammar, node, rule, *, write_if=None, receipt=None):
    """One transition, one Bellman target and all actual commands on the page."""
    tree = grammar[2][0]
    heads = chooser._rule_menu_columns[chooser.r_reduce:]
    unary = torch.where(edits.unary >= 0, heads[edits.unary.clamp_min(0)], -1)
    push = torch.where(pushing, chooser._push_menu_column, -1)
    read = torch.where(edits.understand >= 0, language.rule_names.index('understand'), -1)
    actions = torch.cat((push[:, None], read[:, None], unary), 1)
    nodes = torch.cat((node[:, None], torch.where(stroke >= 0, edits.targets[:, 0], -1)[:, None],
                       torch.where(pushing, C.at(tree), -1)[:, None], edits.understand[:, None],
                       torch.where(edits.unary >= 0, edits.targets, -1)), 1)
    count = (actions >= 0).sum(1) + (stroke >= 0).long() + (node >= 0).long()
    extra = {} if receipt is None else dict(receipt=receipt)
    return tape.record(cursor, features, chosen, cost + unit*count, episode, active,
                       stroke, actions, nodes, write_if=write_if, **extra)
