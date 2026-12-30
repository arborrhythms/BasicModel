"""Attach a grammar choice now and read its value on the next graph ascent."""
from typing import NamedTuple

import torch
from Memory import ParseFrontier as C


class Attachment(NamedTuple):
    kind: torch.Tensor
    local_op: torch.Tensor
    position: torch.Tensor
    stack_arity: torch.Tensor
    valid: torch.Tensor
    applied: torch.Tensor
    action: torch.Tensor
    operator: torch.Tensor
    referent_row: torch.Tensor
    swapped_node: torch.Tensor
    head_role: torch.Tensor
    candidate: torch.Tensor
    rule_id: torch.Tensor | None
    identity: torch.Tensor | None = None
    chunk: None = None
    truth_action: torch.Tensor | None = None
    candidate_intension: torch.Tensor = None


def highlight(owner, current, tree, node):
    """Light the operator and its children without reinterpreting their codes."""
    children = C.gather(tree[C.CHILDREN], node.clamp_min(0))
    slots = torch.cat((node[:, None], children), 1)
    rows = C.gather(tree[C.ROWS], slots.clamp_min(0))
    valid = (node[:, None] >= 0) & (slots >= 0) & (rows >= 0) & (rows < current.size(1))
    poles = C.gather(tree[C.TRUTH], children.clamp_min(0)).to(current)
    drive = torch.stack((torch.ones_like(node), torch.zeros_like(node)), -1).to(current)
    values = torch.cat((drive[:, None], poles), 1)
    seed = torch.zeros_like(current).scatter_reduce(
        1, torch.where(valid, rows, 0)[..., None].expand_as(values),
        torch.where(valid[..., None], values, 0.), 'amax')
    # An operator writes its own node and operands: what a rule built
    # stands in the field, as a published idea does.
    del owner
    lit = torch.maximum(current, torch.where((node >= 0)[:, None, None], seed.clamp_min(0.), 0.)).clamp(0., 1.)
    return lit, seed


def inject(field, inventory, seed, place):
    """Seed one already-consumed reading. Leave unread sensory positions alone."""
    batch = torch.arange(len(place), device=place.device)
    rows = inventory[:, None] if inventory.ndim == 1 else inventory
    values = seed[batch, rows.clamp_min(0)]
    at = torch.arange(field.size(2), device=place.device) == place[:, None]
    return torch.maximum(field, torch.where((rows >= 0)[..., None, None] & at[None, ..., None],
                                            values[:, :, None].to(field), 0.))


def attach(model, chooser, rule, column, grammar, inputs, values=None):
    """The choice already came from Attention. Only install its syntax here."""
    sub, sym, (before, lang, feedback), latches, percept, field, lanes = grammar
    owner = model._concept_owner()
    prior_state = before[C.STATE]
    before = C.attend(before, inputs.current)
    regions = None if torch.compiler.is_compiling() else getattr(model, '_compiled_sentence_regions', None)
    kernel = (regions or {}).get('attach_tree', _attach_tree)
    contracts = None
    if kernel is not _attach_tree:
        if getattr(model.attention.control, '_typed_orders', False):
            from OrderContract import attachment_tables
            contracts = attachment_tables(before[C.BLOCK_ENDS])
        for t in (before[C.PERCEPTS], before[C.PERCEPT_ACTIVITY]):
            torch._dynamo.maybe_mark_dynamic(t, 2)
        # Dynamic word and choice windows are guarded even when passed through.
        widths = (lang[0].size(1), lang[1].size(1))
        for item in lang:
            if torch.is_tensor(item) and item.ndim > 1 and item.size(1) in widths:
                torch._dynamo.maybe_mark_dynamic(item, 1)
    tree, columns, node, pair, swap, applied, modifier, source, restricted, missed = kernel(
        model, chooser, rule, column, before, lang, contracts, values)
    # A rejected or absent attachment writes no stored node, including FA.
    columns_tree = list(tree)
    columns_tree[C.STATE] = torch.where(applied[:, None, None], tree[C.STATE], prior_state)
    tree = tuple(columns_tree)
    if field and field[1].size(1) >= 2:
        arrivals, window, parts = field
        merged = torch.maximum(window[:, :1], window[:, 1:2])
        folded = torch.cat((merged, window[:, 2:], torch.zeros_like(merged)), 1)
        swapped = torch.cat((window[:, 1:2], window[:, :1], window[:, 2:]), 1)
        moved = torch.where(swap[:, None, None], swapped, folded)
        field = arrivals, torch.where(pair[:, None, None], moved, window), parts
    if getattr(model, 'parallel_wff', False):
        grammar = sub, sym, (tree, tuple(columns), feedback), latches, percept, field, lanes
        return grammar, inputs, node, torch.zeros_like(inputs.current), missed
    current, seed = highlight(owner, inputs.current, tree, node)
    # Keep the restricted response in the head basis for the next ascent.
    head_row = C.gather(before[C.ROWS], source.clamp_min(0))
    valid = applied & modifier & (head_row >= 0) & (head_row < seed.size(1))
    at = head_row.clamp(0, seed.size(1) - 1)[:, None, None].expand(-1, 1, 2)
    response = seed.gather(1, at) * restricted.amax(-1)[:, None, None].clamp(0., 1.)
    seed = torch.where(valid[:, None, None], seed.scatter(1, at, response), seed)
    inputs = inputs.with_cognitive(inputs.cognitive_state().with_symbols(current))
    grammar = sub, sym, (tree, tuple(columns), feedback), latches, percept, field, lanes
    return grammar, inputs, node, seed, missed


def observe(model, chooser, rule, column, grammar, *, rounds_left, closing):
    """Retain this round for a constituent lesson, and install nothing.

    Attention took the rule, so the pump never asks the compose layer. The
    lesson scores that layer, and needs what it would have read here: the
    tree before the rule, its clause scope, unary history and occupation.
    Returns what :func:`observed` completes, or None where no lesson runs.
    """
    lesson = getattr(model.attention.control, '_compose_lesson_states', None)
    if lesson is None or torch.compiler.is_compiling():
        return None
    language = model.attention.control
    tree, lang, _ = grammar[2]
    took = rule >= 0
    binary = rule < chooser.r_reduce
    local = torch.where(binary, rule, rule - chooser.r_reduce).clamp_min(0)
    slots = torch.where(closing, language.clause_scope.slots(C.scope(tree), tree[C.DEPTH]), tree[C.BUFFER].size(1))
    with torch.no_grad():
        return language.choose_operation(
            tree, took, slots=slots, allowance=slots, sample=False, rounds_left=rounds_left, closing=closing,
            op_prior=model._chunk_structural_prior(lang[7], len(rule), tree[C.BUFFER]),
            reference_scope=C.scope(tree) if getattr(model, '_sentence_ends', False) else None,
            form_spans=lang[7], previous_unary=lang[22], occupation=lang[24], lesson_slot=column,
            only_rule=(torch.where(took, torch.where(binary, 1, 2), 0), local), observe=True), lang[7][:, :, 1]


def observed(model, chooser, rule, round_, missed):
    """Record the rule the tree took, not the one the compose layer prefers."""
    if round_ is None:
        return
    (slot, window, arguments, route), arrivals = round_
    took = rule >= 0
    binary = took & (rule < chooser.r_reduce)
    local = torch.where(binary, rule, rule - chooser.r_reduce).clamp_min(0)
    def declared(table):
        return (binary & table[local.clamp_max(len(table) - 1)].bool() if len(table)
                else torch.zeros_like(binary))
    swap, bind = declared(chooser._pair_rewrite_rules), declared(chooser._bind_rules)
    kind = torch.where(swap, 3, torch.where(binary, 1, torch.where(took, 2, 0)))
    # A unary rule and a bind read the newest chunk, a pair the two newest.
    newest = (arguments['depth'] - 1).clamp_min(0)
    position = torch.where((kind == 2) | bind, newest, 0)
    route = dict(route, valid=took, kind=kind, op=local, bind=bind, position=position)
    model.attention.control._compose_lesson_states.record(slot, window, arguments, route,
                                                      applied=took & (missed == 0), arrivals=arrivals)


def _attach_tree(model, chooser, rule, column, before, lang, contracts, values=None):
    """Update STM and its grammar journal without capturing the sensory carry."""
    language = model.attention.control
    owner = model._concept_owner()
    binary = rule < chooser.r_reduce
    local = torch.where(binary, rule, rule - chooser.r_reduce).clamp_min(0)

    def lookup(table, default=0):
        return table[local.clamp_max(len(table)-1)] if len(table) else torch.full_like(local, default)

    swap = binary & lookup(chooser._pair_rewrite_rules).bool()
    bind = binary & lookup(chooser._bind_rules).bool()
    kind = torch.where(swap, 3, torch.where(binary, 1, 2))
    arity = torch.where(binary & ~bind, 2, 1)
    op = language.operator_concept(kind, local)
    row = owner._concept_allocator.layer(0).concept_rows(op)
    top = C.at(before)
    may_swap = (getattr(language, 'swap_enabled', True)
                or (model.training and getattr(language, 'soft_open_alpha', 0.) > 0.))
    if values is not None and not (may_swap and any(chooser.pair_rewrites)):
        readable = None
        target = torch.full_like(top, -1)
    else:
        readable = before if values is None else values.dense(before)
        top_value = C.gather(readable[C.BUFFER], top.clamp_min(0))
        target = C.swap_node(readable, top_value)
    attempted = rule >= 0
    ready = attempted & torch.where(swap, target >= 0, before[C.DEPTH] >= arity)
    # The parser can only replay symbolize -> interpret -> sign in that
    # order. A mandatory interpreter already performed the first two.
    from Memory import OCCURRENCE
    from ClauseScope import ClauseScope
    scope = C.scope(before)
    flags = scope[:, 0, 0]
    leaf = C.gather(before[C.HEADS], top.clamp_min(0))[:, 0] == OCCURRENCE
    forced = bool(getattr(owner.interpret, 'mandatory', True))
    symbolized = (flags & ClauseScope.SYMBOLIZED_LEAF) != 0
    interpreted = (flags & ClauseScope.INTERPRETED_LEAF) != 0
    reading = lookup(language.clause_scope.unary_interpret)
    allowed = torch.where(reading == 2, leaf & (not forced),
                          torch.where(reading == 1, symbolized & (not forced), True))
    sign = language.clause_scope.sign_index
    if getattr(language, 'project_enabled', False):
        from OrderContract import rule_id
        projection = C.gather(before[C.RULE], top.clamp_min(0)) == rule_id('project')
        allowed = allowed | ((reading == 2) & projection)
    ready &= binary | torch.where(local == sign, (leaf & forced) | interpreted, allowed)
    journal = language.chunk_journal
    head = torch.where(binary, lookup(journal.binary[:, 0]), lookup(journal.unary[:, 0]))
    # Carry the grammatical head until the next ascent reads this node.
    source = torch.where(binary & ~bind & (head != 2), C.at(before, 1), top)
    if values is not None:
        sources = C.gather(before[C.SOURCES], source.clamp_min(0))
        gains = C.gather(before[C.GAINS], source.clamp_min(0))
    if readable is None:
        operands = torch.stack((source, top), 1).clamp_min(0)
        points, pairs = values.read(before, operands)
        value, _ = points.unbind(1)
        rails, test_rails = pairs.unbind(1)
    else:
        value = C.gather(readable[C.BUFFER], source.clamp_min(0))
        rails = C.gather(readable[C.INTENSION], source.clamp_min(0))
        test_rails = C.gather(readable[C.INTENSION], top.clamp_min(0))
    # A modifier conditions the head. Its occurrence can be a noun or
    # an event phase. No extra case table or grammar network is needed.
    from Language import ModifierLayer
    modifier = binary & lookup(journal.binary[:, 8]).bool()
    from Intensions import Intension, collapse_edge
    restricted = value
    if not getattr(model, 'parallel_wff', False):
        universal, factor = ModifierLayer.restriction(
            rails.transpose(-1, -2), test_rails.transpose(-1, -2))
        restricted_rails = torch.where(universal.transpose(-1, -2), test_rails,
                                       rails * factor.transpose(-1, -2))
        if values is not None:
            use_test = modifier[:, None] & universal.squeeze(-1)
            sources = torch.where(use_test, C.gather(before[C.SOURCES], top.clamp_min(0)), sources)
            gains = torch.where(use_test, C.gather(before[C.GAINS], top.clamp_min(0)),
                                torch.where(modifier[:, None], gains * factor.squeeze(-1), gains))
        restricted = collapse_edge(Intension.from_packed(restricted_rails))
        rails = torch.where(modifier[:, None, None], restricted_rails, rails)
    from FieldLogic import TRUTH_ACTION
    truth_action = torch.where(binary, 0, lookup(journal.unary[:, 10]))
    negate = (truth_action == TRUTH_ACTION['not']) | (truth_action == TRUTH_ACTION['is_not'])
    rails = torch.where(negate[:, None, None], rails.flip(-1), rails)
    value = collapse_edge(Intension.from_packed(rails))
    contract = None
    if getattr(language, '_typed_orders', False):
        contract = torch.where(binary, lookup(language._binary_contracts), lookup(language._unary_contracts))
    action = torch.where(binary, local, (before[C.BUFFER].size(1)-1) * chooser.r_reduce + local)
    choice = Attachment(kind, local, torch.zeros_like(rule), arity, attempted, ready,
                        action, op, row, target, head, value, contract,
                        truth_action=truth_action, candidate_intension=rails)
    # A bind keeps the identity chosen at intake, independently of the
    # semantic row that the next ascent will write into its new node.
    if not getattr(model, 'parallel_wff', False):
        choice = choice._replace(identity=C.gather(before[C.IDENTITY], top.clamp_min(0)))
    choice = language.clause_scope.check_sentence(scope, choice)
    edit = choice
    if values is not None:
        edit = choice._replace(candidate=torch.where(negate[:, None], sources.flip(-1), sources),
                               candidate_intension=torch.where(negate[:, None], gains.flip(-1), gains))
    tree = C.apply_choice(before, edit, contracts=contracts)
    root = C.at(tree)
    applied = choice.applied & (swap | (root != top))
    node = torch.where(applied, torch.where(swap, target, root), -1)
    choice = choice._replace(applied=applied)
    columns = list(lang)
    tree, columns[27] = C.stamp_head(tree, choice.position, column, applied, applied & ~swap, lang[27])
    columns[29] = C.write(lang[29], column, tree[C.DEPTH], applied)
    columns[1:6], columns[14], columns[15], columns[16] = model._tensor_record_operation(
        lang[1:6], lang[14], lang[15], lang[16], column, choice,
        language._cs_binary_rule_ids, language._cs_unary_rule_ids)
    pair = applied & (arity == 2)
    columns[12:14] = model._tensor_record_operands(lang[12], lang[13], column, before, pair)
    scope, ended = language.clause_scope.apply(scope, choice, column)
    tree = C.set_head_scope(tree, scope[:, 0], applied & ~swap)
    columns[18] = C.write(lang[18], column, ended, applied)
    columns[22] = language.update_unary_history(lang[22], choice)
    from PartsOfSpeech import update_flow
    columns[24] = update_flow(lang[24], choice, language._occupation_binary_flow, language._occupation_unary_flow)
    return tree, tuple(columns), node, pair, swap, applied, modifier, source, restricted, (attempted & ~applied).long()


def result_peak(field, inventory, seed, place):
    """Read one location per lane, preferring a response over the stimulus.

    The operator was lit at full strength. Ranking it against its own
    responses would simply copy the command on every sub-unit response.
    If no new seat responded, retain the strongest original witness.
    """
    from Spaces import ConceptualSpace
    batch = torch.arange(len(place), device=place.device)
    rows = inventory[:, None] if inventory.ndim == 1 else inventory
    values = field.evidence[:, batch, place.clamp_min(0)]
    lit = seed[batch, rows.clamp_min(0)].ne(0).any(-1)
    response = (rows >= 0) & ~lit & values.detach().gt(0).any(-1)
    keep = response | ~response.any(0)
    return ConceptualSpace.strongest_concept(torch.where(keep[..., None], values, 0.).unsqueeze(2),
                             inventory, field.concept_ids, (place >= 0)[:, None], seed.size(1))


def finish(model, grammar, node, place, ascent, seed):
    """Write the next ascent's answer without disturbing the syntax."""
    tree, lang, feedback = grammar[2]
    if getattr(model.attention.control, 'project_enabled', False):
        # The exact value lives beside the head. A responding neighbor is
        # never promoted to the identity of this composite.
        return grammar
    owner = model._concept_owner()
    peak = result_peak(ascent[0], ascent[6], seed, place)
    from OrderContract import state_action
    readout = state_action(C.gather(tree[C.RULE], node.clamp_min(0))) != 0
    old_truth = C.gather(tree[C.TRUTH], node.clamp_min(0))
    old_state = C.gather(tree[C.STATE], node.clamp_min(0))
    truth = torch.where(readout[:, None], old_truth, peak.evidence)
    evidence_state = torch.cat((torch.where(readout[:, None], old_state[..., :2], peak.evidence),
                                old_state[..., 2:]), -1)
    # Attachments inherit the grammatical head's poles. A responding
    # seat changes only the name and evidence of a composite.
    if tree[C.INTENSION].ndim == 3:
        tree = C.put(tree, node, {C.ROWS: peak.row, C.TRUTH: truth,
                                  C.STATE: evidence_state, C.ACTIVATIONS: peak.evidence.sum(-1)},
                     (node >= 0) & (peak.row >= 0))
        return (*grammar[:2], (tuple(tree), lang, feedback), *grammar[3:])
    codes = owner.similarity_codebook.lookup_rows(peak.row.clamp_min(0), streams=True)
    old = C.gather(tree[C.BUFFER], node.clamp_min(0))
    value = torch.cat((codes.to(old), old[:, codes.size(1):]), 1)
    # A responding seat whose code is still empty names the node but says
    # nothing about it. The head's carried content stays until a seat with
    # content answers; otherwise every later join, and the sentence object
    # a bind reserves, reads an empty operand.
    value = torch.where(codes.ne(0).any(-1, keepdim=True), value, old)
    old_rails = C.gather(tree[C.INTENSION], node.clamp_min(0))
    old_buf = C.gather(tree[C.BUFFER], node.clamp_min(0))
    composed = C.gather(tree[C.CHILDREN], node.clamp_min(0))[..., 0] >= 0
    rails = torch.where(composed[:, None, None], old_rails, torch.stack((value, torch.zeros_like(value)), -1))
    buf = torch.where(composed[:, None], old_buf, value)
    tree = C.put(tree, node, {C.ROWS: peak.row, C.BUFFER: buf, C.INTENSION: rails, C.TRUTH: truth,
                              C.STATE: evidence_state,
                              C.ACTIVATIONS: peak.evidence.sum(-1)}, (node >= 0) & (peak.row >= 0))
    return (*grammar[:2], (tuple(tree), lang, feedback), *grammar[3:])


def close(path, present):
    """Publish the final vine for the same root and reconstruction readers."""
    tree, lang, feedback = path
    columns = list(lang)
    slot = torch.zeros_like(tree[C.DEPTH])
    stack = C.buffer_stack_view(tree)
    newest = C.gather(tree[C.BUFFER], C.at(tree).clamp_min(0))
    columns[6] = C.write(lang[6], slot, newest, present & (tree[C.DEPTH] > 0))
    live = torch.nn.functional.pad(stack[:, :3], (0, 0, 0, max(0, 3 - stack.size(1))))
    columns[10] = C.write(lang[10], slot, live.flatten(1), present)
    columns[11] = C.write(lang[11], slot, torch.where(tree[C.DEPTH] > 0, tree[C.DEPTH], -1), present)
    return tree, tuple(columns), feedback
