"""Tick-by-tick execution of the ordered STM roots.

A physical node belongs to one stream, occurrence, timeline and binding.
Sharing is by that address only. No equality test on intensions coalesces
different uses. Pure grammar applications read the incoming node bank and
publish to a fresh bank at the boundary. Contextual results (bind, modifier)
keep the value staged by the grammar, as in TreeEvaluation.
"""
from typing import NamedTuple

import torch

from CognitiveState import CognitiveState
from Memory import ParseFrontier as C


class RootTick(NamedTuple):
    advanced: torch.Tensor   # [stream, node], one update per distinct node
    choices: torch.Tensor    # [stream, node], selected operation concept or -1
    writes: torch.Tensor     # [stream, root], target row, -1 for no base write
    complete: torch.Tensor   # [stream, root]
    values: torch.Tensor     # [stream, root, width]
    costs: torch.Tensor      # [stream, root]
    symbols: torch.Tensor    # post-tick field including both evidence lanes


class RootRun(NamedTuple):
    field: CognitiveState
    tree: tuple
    ready: torch.Tensor
    failed: torch.Tensor
    costs: torch.Tensor
    history: tuple

    def view(self):
        """Expose computed values by pass-through symbols, including rowless roots."""
        identities = self.field.bind_slice if self.field.bind_slots else None
        return self.field.stored().with_tree(self.tree, identities)


def _apply_intension(kernel, *operands):
    from Intensions import Intension
    width = operands[0].size(-1) // 2
    layer = getattr(kernel, 'gl', kernel)
    if getattr(layer, 'intension_negation', False):
        return operands[0].reshape(*operands[0].shape[:-1], width, 2).flip(-1).flatten(-2)
    pairs = tuple(Intension.from_packed(v.reshape(*v.shape[:-1], width, 2)) for v in operands)
    if getattr(layer, 'paired_readout', False):
        return layer.compose_intension(*pairs).packed().flatten(-2)
    batched = kernel(*(torch.cat((p.pos, p.neg), 0) for p in pairs))
    made = Intension(*batched.chunk(2, 0))
    return made.packed().flatten(-2)


def _edge(values):
    from Intensions import Intension, collapse_edge
    return collapse_edge(Intension.from_packed(values.reshape(*values.shape[:-1], values.size(-1)//2, 2)))


def _serial(table, masks, values, left, right):
    """Reference order: stream, physical node. No tick sees its own writes."""
    first, second = C.gather(values, left), C.gather(values, right)
    results = []
    for b in range(values.shape[0]):
        row = []
        for n in range(values.shape[1]):
            point = values[b, n]
            for (_, arity, kernel, _), mask in zip(table, masks):
                run = mask[b, n]
                if not torch.compiler.is_compiling() and not bool(run):
                    continue
                # Compiled reference keeps an inactive slot out of the
                # kernel's domain even when another application uses it.
                a = torch.where(run, first[b, n], .5)[None, None]
                if arity == 2:
                    other = torch.where(run, second[b, n], .5)[None, None]
                    made = _apply_intension(kernel, a, other)
                else:
                    made = _apply_intension(kernel, a)
                point = torch.where(run, made[0, 0].to(point), point)
            row.append(point)
        results.append(torch.stack(row))
    return torch.stack(results)


def _batched(table, masks, values, left, right, ordered):
    """Each kernel has one grammar signature and a common node layout.

    Eager compacts the live rows. Capture uses the bounded stream x node
    bank, with no data-dependent output sizes or host dispatch decisions.
    """
    result = values
    if torch.compiler.is_compiling():
        # Every variant reads the same incoming tick, even for shared children.
        first_bank, second_bank = C.gather(values, left), C.gather(values, right)
    for index, ((_, arity, kernel, _), mask) in enumerate(zip(table, masks)):
        if torch.compiler.is_compiling():
            first = torch.where(mask[..., None], first_bank, .5)
            if arity == 2:
                second = torch.where(mask[..., None], second_bank, .5)
                made = _apply_intension(kernel, first, second)
            else:
                made = _apply_intension(kernel, first)
            result = torch.where(mask[..., None], made.to(result), result)
        else:
            b, n = mask.nonzero(as_tuple=True)
            if not len(b):
                continue
            first = values[b, left[b, n]][:, None]
            args = (first, values[b, right[b, n]][:, None]) if arity == 2 else (first,)
            if index in ordered:
                # nonzero enumerates stream then physical node, just like
                # the reference. Keep parameter reductions in that order.
                made = torch.cat([_apply_intension(kernel, *point) for point in zip(*(x.split(1) for x in args))])
            else:
                made = _apply_intension(kernel, *args)
            result = result.index_put((b, n), made[:, 0].to(result))
    return result


def _publish(incoming, rows, evidence, write):
    """Coincident writes join by independent maxima. No root is pooled."""
    base = incoming.effective_base
    target = torch.where(write, rows, base)
    value = incoming.symbols
    # A private spare row absorbs masked writes, never the first concept
    # or any of the temporary binding, perception, or proprioception seats.
    padded = torch.nn.functional.pad(value[:, :base], (0, 0, 0, 1))
    added = padded.scatter_reduce(1, target[..., None].expand_as(evidence),
                                  evidence.to(value), 'amax', include_self=True)
    return incoming.with_symbols(added[:, :base])


class RootExecutor:
    """Grammar adapters resolved outside graph capture, shared with parsing.

    Pass the current selected root mask and the number of available ticks.
    A primitive becomes ready on its first tick. An operator becomes ready
    one tick after its last operand. Definitions may optionally supply a
    [B,N] dependency table of source concept rows (-1 for no dependency).
    They target seated kinds. Lower members read the frozen input, while
    recurrent members read only the previous tick.

    Registered modules with parameters retain scalar application order.
    Set batch_trainable=True only when reduction-order differences are
    acceptable. Plain callables must be pure and parameter-free.
    """
    def __init__(self, kernels, *, ramsified_orders=None, rule_ids=None, batch_trainable=False):
        from Language import illegal_operator_cost, round_cost
        from OrderContract import rule_id
        from OrderPolicy import ramsified

        self.ramsified = ramsified() if ramsified_orders is None else bool(ramsified_orders)
        self.round_cost = round_cost()
        self.illegal_cost = illegal_operator_cost()
        self.table = tuple(kernels)
        # Even pointwise learned maps can reduce shared parameter gradients
        # in a different order across a batch. Resolve the policy once with
        # the grammar, including frozen parameters that may later be thawed.
        self.ordered = tuple(
            i for i, (_, _, op, _) in enumerate(self.table)
            if not batch_trainable and isinstance(op, torch.nn.Module)
            and next(op.parameters(), None) is not None)
        ids = {} if rule_ids is None else rule_ids
        self.rules = tuple(ids.get(name, rule_id(name)) for _, _, _, name in self.table)
        if len({key for key, _, _, _ in self.table}) != len(self.table):
            raise ValueError("ambiguous tree operation")
        self.pending, self.modifier, self.bind, self.marker = (
            ids.get(name, rule_id(name)) for name in ('pending', 'modifier', 'bind', 'marker'))

    @classmethod
    def from_language(cls, language, *, batch_trainable=False):
        from TreeEvaluation import kernels
        rules = (*language._compose_binary_rules, *language._compose_unary_rules)
        ids = {rule.method_name: rule.rule_id for rule in rules
               if getattr(rule, 'order_contract', None) is not None}
        return cls(kernels(language), rule_ids=ids, batch_trainable=batch_trainable)

    def automatic(self, language, field, tree, present):
        """Settle the forest without keeping tick history or reading its depth."""
        selected = (C.vine(tree) >= 0) & present[:, None]
        return self._run(field, tree, selected, automatic=(language, present))

    def __call__(self, field, tree, selected=None, *, ticks=1, concurrent=True, dependencies=None, settle=False):
        return self._run(field, tree, selected, ticks=ticks, concurrent=concurrent,
                         dependencies=dependencies, settle=settle)

    def _run(self, field, tree, selected, *, ticks=1, concurrent=True, dependencies=None,
             settle=False, automatic=None):
        if ticks < 1:
            raise ValueError("execution needs at least one tick")
        roots = C.vine(tree)
        if selected is None:
            selected = roots >= 0
        if selected.shape != roots.shape or selected.dtype != torch.bool:
            raise ValueError("select root positions with a boolean mask")
        values, rows = tree[C.INTENSION].flatten(-2), tree[C.ROWS]
        operators, rules = tree[C.OPERATOR], tree[C.RULE]
        n = rows.shape[1]
        left, right = tree[C.CHILDREN].unbind(-1)
        a, b = left.clamp(0, n - 1), right.clamp(0, n - 1)
        if torch.compiler.is_compiling():
            # Grammar-table rank is part of the inventory layout. The
            # active root count can change freely within that layout.
            torch._dynamo.mark_static(tree[C.BLOCK_ENDS], 1)
        orders = C.orders(tree)
        index = roots.clamp(0, n - 1)
        seat = rows.gather(1, index)
        matched = []
        primitive = (operators < 0) & (rules < 0) & (left < 0) & (right < 0)
        contextual = (rules == self.bind) | (rules == self.modifier) | (rules == self.pending) | (rules == self.marker)
        supported = primitive | contextual
        for (concept, arity, _, _), rule in zip(self.table, self.rules):
            match = ((operators == concept) & (rules == rule) & (rules >= 0) & (left >= 0)
                     & ((right >= 0) if arity == 2 else (right < 0)))
            matched.append(match)
            supported = supported | match

        invalid = ((orders < 0) | ~supported | (left >= n) | (right >= n)
                   | (left < -1) | (right < -1))
        if dependencies is not None:
            if dependencies.shape != rows.shape:
                raise ValueError("one dependency row per STM node is required")
            source = dependencies
            ends = tree[C.BLOCK_ENDS]
            ranks = (source[..., None] >= ends[:, None]).sum(-1)
            permitted = ((orders > 0) & (rows >= 0) & (rows < field.effective_base)
                         & (source < field.effective_base) & (ranks < ends.shape[1]))
            recurrent = (ranks >= orders).gather(1, index)
            if self.ramsified:
                permitted = permitted & (ranks < orders)
            invalid = invalid | (source < -1) | ((source >= 0) & ~permitted)
        # Never commit a partial update under an invalid root. A pending
        # subtree can feed a modifier, but as a root it stays suspended.
        # Pass distinct masks across the higher-order boundary. The
        # unbound child columns alias one another's underlying storage.
        has_left, has_right = left >= 0, right >= 0

        pending = rules == self.pending
        consumed = (rules == self.modifier) & pending.gather(1, b) & has_left

        def propagate(old, waiting, changed):
            bad = old | (has_left & old.gather(1, a)) | (has_right & old.gather(1, b))
            opened = (waiting | (has_left & waiting.gather(1, a))
                      | (has_right & ~consumed & waiting.gather(1, b)))
            return bad, opened, ((bad != old) | (opened != waiting)).any()

        changed = (invalid | pending).any()
        if automatic is not None:
            # N edges suffice even with sharing. Cycles cannot become ready.
            ready_nodes = torch.zeros_like(invalid)
            for _ in range(n):
                invalid, pending, changed = propagate(invalid, pending, changed)
                ready_nodes = ((~has_left | ready_nodes.gather(1, a))
                               & (~has_right | ready_nodes.gather(1, b)))
        elif torch.compiler.is_compiling():
            invalid, pending, _ = torch.while_loop(
                lambda old, waiting, changed: changed.clone(), propagate,
                (invalid, pending, changed))
        else:
            while bool(changed):
                invalid, pending, changed = propagate(invalid, pending, changed)
        suspended = pending.gather(1, index)
        failed = selected & ((roots < 0) | (roots >= n) | invalid.gather(1, index))
        live = selected & ~failed & ~suspended
        starts = rows.new_zeros(len(rows), n + 1, dtype=torch.bool).scatter(
            1, torch.where(live, roots, n), live)[:, :n]
        # A dangling edge elsewhere in the pool must not invalidate
        # a disjoint selection or index outside its physical bounds.
        safe = list(tree)
        safe[C.CHILDREN] = tree[C.CHILDREN].clamp(-1, n - 1)
        under = C.under(tuple(safe), starts)
        if automatic is not None:
            from TreeEvaluation import evaluate
            language, present = automatic
            multi = ((tree[C.DEPTH] > 1) & present).any()
            # With no inter-root dependencies the final tree is one
            # bottom-up evaluation and writes commute by maximum.
            matched_nodes = torch.stack(matched).any(0) if matched else torch.zeros_like(under)
            eligible = ~multi | (under & ready_nodes & matched_nodes)
            result = list(tree)
            from Intensions import collapse_edge
            pair, computed = evaluate(language, tree, eligible=eligible, intensions=True)
            result[C.INTENSION] = torch.where(computed[..., None, None], pair.packed(), tree[C.INTENSION])
            result[C.BUFFER] = torch.where(computed[..., None], collapse_edge(pair), tree[C.BUFFER])
            evidence = C.gather(tree[C.TRUTH], index)
            positive = tree[C.ACTIVATIONS].gather(1, index)
            fallback = torch.stack((positive, torch.zeros_like(positive)), -1)
            evidence = torch.where(evidence.ne(0).any(-1, keepdim=True), evidence, fallback)
            write = multi & live & ready_nodes.gather(1, index) & (seat >= 0) & (seat < field.effective_base)
            return _publish(field, seat, evidence, write), tuple(result)
        known = torch.zeros_like(under)
        costs = failed.to(values) * self.illegal_cost
        history = []
        ready = torch.zeros_like(live)
        # Static capture cannot split a data-dependent number of active
        # nodes. A menu with learned kernels keeps the reference schedule
        # there unless the caller explicitly accepts batched reductions.
        batch = concurrent and not (self.ordered and torch.compiler.is_compiling())
        for _ in range(ticks):
            previous = field.symbols if field.previous is None else field.previous
            advance = under & ~known & ((left < 0) | known.gather(1, a)) & ((right < 0) | known.gather(1, b))
            masks = tuple(advance & match for match in matched)
            values = (_batched(self.table, masks, values, a, b, self.ordered) if batch
                      else _serial(self.table, masks, values, a, b))
            known = known | advance
            complete = live & known.gather(1, index)
            writes = complete & ~ready
            evidence = C.gather(tree[C.TRUTH], index)
            positive = tree[C.ACTIVATIONS].gather(1, index)
            fallback = torch.stack((positive, torch.zeros_like(positive)), -1)
            evidence = torch.where(evidence.ne(0).any(-1, keepdim=True), evidence, fallback)
            if dependencies is not None:
                read = dependencies.gather(1, index)
                at = read.clamp(0, field.effective_base - 1)
                prior = C.gather(previous, at)
                direct = C.gather(field.symbols, at)
                member = torch.where(recurrent[..., None], prior, direct)
                evidence = torch.where((read >= 0)[..., None], member, evidence)
                writes = writes | (complete & (read >= 0))
            write = writes & (seat >= 0) & (seat < field.effective_base)
            field = _publish(field, seat, evidence, write)
            if dependencies is not None:
                field = field._replace(previous=torch.where(write.any(1)[:, None, None], field.symbols, previous))
            cost = (live & ~ready).to(values) * self.round_cost
            costs = costs + cost
            ready = complete
            history.append(RootTick(advance, torch.where(advance, operators, -1),
                                    torch.where(write, seat, -1), complete,
                                    torch.where(complete[..., None], _edge(C.gather(values, index)), 0.),
                                    cost, field.symbols))
            if settle and not torch.compiler.is_compiling() and not bool((live & ~ready).any()):
                break
        result = list(tree)
        applied = known & (torch.stack(matched).any(0) if matched else torch.zeros_like(known))
        result[C.INTENSION] = torch.where(applied[..., None, None], values.reshape_as(tree[C.INTENSION]), tree[C.INTENSION])
        result[C.BUFFER] = torch.where(applied[..., None], _edge(values), tree[C.BUFFER])
        return RootRun(field, tuple(result), ready, failed, costs, tuple(history))
