"""The STM tree computed at once (item 1.4; Alec, 2026-12-04).

STM holds an unreduced tree: its leaves are the words (and whatever else was
pushed) with their values, and every operator applied is a node over what it
read. Meaning is a computation over that tree. :func:`evaluate` computes
every node's value from the leaves up, each operator's kernel on its
children's values, and stores nothing: what the tree holds is its structure
and its leaves.

The tree's order is preorder: the root, then its left, then its right, so an
operator is met before what it reads. :func:`evaluate` does not walk: each
round computes every node whose children are known, and its result does not
depend on an order. A compiled step that walks the tree walks it in preorder.

An operator whose value is not a function of its children alone keeps the
value its node holds. This covers ``bind`` (the referent comes from MTM)
and nodes with no operator.
"""
import torch

from HostReads import free

from Memory import ParseFrontier


def _cached_kernels_state(language):
    """Return ``(found_tuple, concepts_dev, concepts_tensor)`` cached per language table version."""
    layer = language.language_layer.operation_layer
    speech = getattr(language, 'parts_of_speech', None)
    symbols = None if speech is None else speech._operation_symbols
    bin_ops = language._parse_binary_operators
    un_ops = language._parse_unary_operators
    key = (
        id(layer),
        id(symbols), -1 if symbols is None else getattr(symbols, '_version', 0),
        id(bin_ops), getattr(bin_ops, '_version', 0),
        id(un_ops), getattr(un_ops, '_version', 0),
        len(language._compose_binary_rules), len(language._compose_unary_rules),
        len(layer.ops), len(layer.unary_ops),
        tuple(layer.pair_rewrites), tuple(layer.bind_rules),
    )
    cached = language.__dict__.get('_tree_eval_kernels_cache')
    if cached is not None and cached[0] == key:
        return cached
    if symbols is None or not symbols.numel():
        found = ()
    else:
        sym_cpu = symbols.detach().cpu().tolist()
        bin_cpu = bin_ops.detach().cpu().tolist()
        un_cpu = un_ops.detach().cpu().tolist()
        found_list = []
        for kind, rules, adapters, table_cpu in (
                (1, language._compose_binary_rules, layer.ops, bin_cpu),
                (2, language._compose_unary_rules, layer.unary_ops, un_cpu)):
            if not table_cpu:
                continue
            last = len(table_cpu) - 1
            for place, (rule, adapter) in enumerate(zip(rules, adapters, strict=True)):
                if kind == 1 and (layer.pair_rewrites[place] or layer.bind_rules[place]):
                    continue
                concept = int(sym_cpu[table_cpu[min(place, last)]])
                if concept >= 0:
                    found_list.append((concept, 3 - kind, adapter, rule.method_name))
        from collections import Counter
        key_counts = Counter((c, arity) for c, arity, _, _ in found_list)
        found = tuple(entry for entry in found_list if key_counts[(entry[0], entry[1])] == 1)
    entry = (key, found, None, None)
    if not torch.compiler.is_compiling():
        language.__dict__['_tree_eval_kernels_cache'] = entry
    return entry


def _kernels_and_concepts(language, device):
    """Return ``(table_list, concepts_tensor)`` reusing device-cached operator concepts."""
    key, found, concepts_dev, concepts_t = _cached_kernels_state(language)
    if not found:
        return [], None
    if concepts_dev != device or concepts_t is None:
        concepts_t = torch.tensor([entry[0] for entry in found], dtype=torch.long, device=device)
        if not torch.compiler.is_compiling():
            language.__dict__['_tree_eval_kernels_cache'] = (key, found, device, concepts_t)
    return list(found), concepts_t


def kernels(language):
    """Each compose rule that computes its node from its children:
    ``(concept, arity, adapter, name)``; ``concept`` is the operator's
    concept, the value a node's ``OPERATOR`` holds."""
    return list(_cached_kernels_state(language)[1])


def evaluate(language, tree, *, leaves=None, eligible=None, intensions=False):
    """``[B, C, D]``: every node's value computed from the leaves up, and
    ``[B, C]`` where a node was computed (a rule's node whose operator has a
    kernel). ``leaves`` ``[B, C, D]`` gives the leaves' values in place of
    the tree's own (``BUFFER``); the gradient of a computed node reaches the
    leaves it stands over. A round computes every node whose children are
    known on CPU. The masked schedule advances one node per lane.
    As in OperatorStores, replay the stored operands directly. Applying
    content_operand here would erase the position bands a second time."""
    from Intensions import Intension, positive, collapse_edge
    rails = tree[ParseFrontier.INTENSION] if leaves is None else positive(leaves).packed()
    # The schedule has one coordinate axis. Packing preserves both rails;
    # only the kernel adapter and final graph boundary interpret that axis.
    width = rails.size(-2)
    value = rails.flatten(-2)
    def finish(value, computed):
        pair = Intension.from_packed(value.reshape(*value.shape[:-1], width, 2))
        return (pair if intensions else collapse_edge(pair)), computed
    def apply(adapter, *operands):
        layer = getattr(adapter, 'gl', adapter)
        if getattr(layer, 'intension_negation', False):
            return operands[0].reshape(*operands[0].shape[:-1], width, 2).flip(-1).flatten(-2)
        pairs = tuple(Intension.from_packed(v.reshape(*v.shape[:-1], width, 2)) for v in operands)
        if hasattr(layer, 'compose_intension'):
            made = layer.compose_intension(*pairs)
        else:
            batched = adapter(*(torch.cat((p.pos, p.neg), 0) for p in pairs))
            made = Intension(*batched.chunk(2, 0))
        return made.packed().flatten(-2)
    children, operator = tree[ParseFrontier.CHILDREN], tree[ParseFrontier.OPERATOR]
    left, right = children[..., 0], children[..., 1]
    held = ParseFrontier.held(tree)
    table, concepts = _kernels_and_concepts(language, operator.device)
    if not table:
        return finish(value, torch.zeros_like(held))
    computable = held & (left >= 0) & (operator[..., None] == concepts).any(-1)
    if eligible is not None:
        computable = computable & eligible
    # A leaf, and a node no kernel computes, is known as it stands.
    known = held & ~computable
    out = value
    computed = torch.zeros_like(held)
    if not free(value):
        # A mask keeps even an idle lane's adapter activations live for
        # backward. Save the bank once per block and replay only pure kernels.
        siblings = eligible is not None and held.shape[1] <= 8
        def advance(out, known, computed, steps):
            for _ in range(steps):
                left_known = known.gather(1, left.clamp_min(0)) | (left < 0)
                right_known = known.gather(1, right.clamp_min(0)) | (right < 0)
                ready = computable & ~known & left_known & right_known
                # On small trees run all siblings in one tick, preserving
                # the tick executor's gradient reduction for shared children.
                # Larger banks bound adapter memory to one node per stream.
                if siblings:
                    slot = torch.arange(held.shape[1], device=held.device)[None].expand_as(held)
                    valid = ready
                else:
                    slot = ready.long().argmax(1, keepdim=True)
                    valid = ready.gather(1, slot)
                op = operator.gather(1, slot)
                lhs, rhs = left.gather(1, slot), right.gather(1, slot)
                def read(index):
                    return out.gather(1, index.clamp_min(0)[..., None].expand(-1, -1, out.shape[-1]))
                if siblings:
                    result = out
                    batch = torch.arange(len(held), device=held.device)[:, None]
                    first, second = out[batch, lhs.clamp_min(0)], out[batch, rhs.clamp_min(0)]
                else:
                    result, first, second = read(slot), read(lhs), read(rhs)
                taken = computed.gather(1, slot)
                for concept, arity, adapter, _ in table:
                    match = valid & (op == concept) & ((rhs >= 0) if arity == 2 else (rhs < 0))
                    args = [torch.where(match[..., None], x, .5) for x in (first, second)[:arity]]
                    result = torch.where(match[..., None], apply(adapter, *args).to(out), result)
                    taken = taken | match
                out = (result if siblings else
                       out.scatter(1, slot[..., None].expand_as(result), result))
                computed = computed.scatter(1, slot, taken)
                known = known.scatter(1, slot, known.gather(1, slot) | valid)
            return out, known, computed

        seats = held.shape[1]
        if torch.is_grad_enabled() and not torch.compiler.is_compiling() and seats > 8:
            from torch.utils.checkpoint import checkpoint
            from HostReads import checkpoint_context
            for start in range(0, seats, 8):
                out, known, computed = checkpoint(
                    advance, out, known, computed, min(8, seats - start), use_reentrant=False,
                    context_fn=checkpoint_context)
        else:
            out, known, computed = advance(out, known, computed, seats)
        return finish(out, computed)

    for _ in range(held.shape[1]):
        left_known = known.gather(1, left.clamp_min(0)) | (left < 0)
        right_known = known.gather(1, right.clamp_min(0)) | (right < 0)
        ready = computable & ~known & left_known & right_known
        if not bool(ready.any()):
            break
        updates = []
        for concept, arity, adapter, _ in table:
            mask = ready & (operator == concept) & ((right >= 0) if arity == 2 else (right < 0))
            index = mask.nonzero()
            if not len(index):
                continue
            row, node = index.unbind(-1)
            first = out[row, left[row, node]][:, None]
            if arity == 2:
                second = out[row, right[row, node]][:, None]
                made = apply(adapter, first, second)
            else:
                made = apply(adapter, first)
            updates.append((row, node, made[:, 0]))
        if updates:
            rows = torch.cat([u[0] for u in updates])
            nodes = torch.cat([u[1] for u in updates])
            out = out.index_put((rows, nodes), torch.cat([u[2] for u in updates]).to(out))
            computed = computed.index_put((rows, nodes), torch.ones_like(rows, dtype=torch.bool))
        # A ready node no kernel took (its arity differs from its children's
        # count) is known as it stands.
        known = known | ready
    return finish(out, computed)


def swapped_root_value(language, tree, root):
    """Evaluate a transposed root using its own operator and both child values."""
    slots = root.clamp_min(0)
    sides = ParseFrontier.gather(tree[ParseFrontier.CHILDREN], slots)
    operator = ParseFrontier.gather(tree[ParseFrontier.OPERATOR], slots)
    values = tree[ParseFrontier.BUFFER]
    result = ParseFrontier.gather(values, slots)
    children = ParseFrontier.gather(values, sides.clamp_min(0))
    layer = language.language_layer.operation_layer
    symbols = language.parts_of_speech._operation_symbols
    table = language._parse_binary_operators
    if not table.numel() or not symbols.numel():
        return result
    concepts = symbols.to(root.device)[table.to(root.device)]
    for i, (rule, adapter) in enumerate(zip(language._compose_binary_rules, layer.ops, strict=True)):
        if layer.pair_rewrites[i] or layer.bind_rules[i]:
            continue
        match = (root >= 0) & (operator >= 0) & (operator == concepts[i])
        impl = getattr(adapter, 'gl', adapter)
        content = getattr(impl, 'content_operand', None)
        operands = torch.where(match[:, None, None], children, .5)
        right_child, left_child = operands[:, 1:2], operands[:, :1]
        if callable(content):
            right_child, left_child = content(right_child), content(left_child)
        swapped = adapter(right_child, left_child)[:, 0]
        result = torch.where(match[:, None], swapped.to(result), result)
    return result


def compiled(language, tree):
    """``tree`` computed at ``done``: every node a kernel computes holds its
    value from the leaves up (:func:`evaluate`). In the loop ``interpret``
    made its node and computed nothing; here it is computed, and each node
    over it again from what it now holds."""
    from Intensions import collapse_edge
    values, computed = evaluate(language, tree, intensions=True)
    result = list(tree)
    result[ParseFrontier.INTENSION] = torch.where(computed[..., None, None], values.packed(), tree[ParseFrontier.INTENSION])
    result[ParseFrontier.BUFFER] = torch.where(computed[..., None], collapse_edge(values).to(tree[ParseFrontier.BUFFER]), tree[ParseFrontier.BUFFER])
    return tuple(result)
