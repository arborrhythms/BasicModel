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
value its node holds: ``bind`` (its referent is what MTM reaches) and
``compound`` (its cases are staged for the sentence), and a node that names
no operator.
"""
import torch

from HostReads import free
from Memory import STMChunks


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
                if rule.method_name == 'compound':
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


def evaluate(language, tree, *, leaves=None):
    """``[B, C, D]``: every node's value computed from the leaves up, and
    ``[B, C]`` where a node was computed (a rule's node whose operator has a
    kernel). ``leaves`` ``[B, C, D]`` gives the leaves' values in place of
    the tree's own (``BUFFER``); the gradient of a computed node reaches the
    leaves it stands over. A round computes every node whose children are
    known, so the rounds are the tree's height. Where a read of the tree
    would wait for the device, :func:`_evaluate_in_order` computes the same."""
    value = tree[STMChunks.BUFFER] if leaves is None else leaves
    children, operator = tree[STMChunks.CHILDREN], tree[STMChunks.OPERATOR]
    left, right = children[..., 0], children[..., 1]
    held = STMChunks.held(tree)
    table, concepts = _kernels_and_concepts(language, operator.device)
    if not table:
        return value, torch.zeros_like(held)
    computable = held & (left >= 0) & (operator[..., None] == concepts).any(-1)
    # A leaf, and a node no kernel computes, is known as it stands.
    known = held & ~computable
    if not free(value):
        return _evaluate_in_order(table, value, left, right, operator, computable, known)
    out = value
    computed = torch.zeros_like(held)
    for _ in range(held.shape[1]):
        left_known = known.gather(1, left.clamp_min(0)) | (left < 0)
        right_known = known.gather(1, right.clamp_min(0)) | (right < 0)
        ready = computable & ~known & left_known & right_known
        if not bool(ready.any()):  # free(value)
            break
        updates = []
        for concept, arity, adapter, _ in table:
            mask = ready & (operator == concept) & ((right >= 0) if arity == 2 else (right < 0))
            index = mask.nonzero()  # free(value)
            if not len(index):
                continue
            row, node = index.unbind(-1)
            impl = getattr(adapter, 'gl', adapter)
            content = getattr(impl, 'content_operand', None)
            first = out[row, left[row, node]][:, None]
            if callable(content):
                first = content(first)
            if arity == 2:
                second = out[row, right[row, node]][:, None]
                if callable(content):
                    second = content(second)
                made = adapter(first, second)
            else:
                made = adapter(first)
            updates.append((row, node, made[:, 0]))
        if updates:
            rows = torch.cat([u[0] for u in updates])
            nodes = torch.cat([u[1] for u in updates])
            out = out.index_put((rows, nodes), torch.cat([u[2] for u in updates]).to(out))
            computed = computed.index_put((rows, nodes), torch.ones_like(rows, dtype=torch.bool))
        # A ready node no kernel took (its arity differs from its children's
        # count) is known as it stands.
        known = known | ready
    return out, computed


def _operand(adapter, value):
    content = getattr(getattr(adapter, 'gl', adapter), 'content_operand', None)
    return content(value) if callable(content) else value


def _evaluate_in_order(table, value, left, right, operator, computable, known):
    """:func:`evaluate` with fixed shapes and no read of the tree: each step
    computes, in every stream, the first node whose children are known. A
    stream with no such node is left as it is, so as many steps as there are
    places reach every node of any tree."""
    out, computed = value, torch.zeros_like(known)
    for _ in range(known.shape[1]):
        ready = (computable & ~known
                 & (known.gather(1, left.clamp_min(0)) | (left < 0))
                 & (known.gather(1, right.clamp_min(0)) | (right < 0)))
        node = ready.int().argmax(1, keepdim=True)
        live = ready.gather(1, node)
        at_left, at_right, made_by = (part.gather(1, node) for part in (left, right, operator))
        first, second = (STMChunks.gather(out, at.clamp_min(0)) for at in (at_left, at_right))
        result, taken = STMChunks.gather(out, node), torch.zeros_like(live)
        for concept, arity, adapter, _ in table:
            mask = live & (made_by == concept) & ((at_right >= 0) if arity == 2 else (at_right < 0))
            # A stream the rule does not take gives it an operand whose
            # gradient is finite, and takes nothing from it.
            operands = [_operand(adapter, torch.where(mask[..., None], side, .5))
                        for side in (first, second)[:arity]]
            result = torch.where(mask[..., None], adapter(*operands).to(out), result)
            taken = taken | mask
        out = out.scatter(1, node[..., None].expand_as(result), result)
        computed = computed.scatter(1, node, computed.gather(1, node) | taken)
        known = known.scatter(1, node, known.gather(1, node) | live)
    return out, computed


def swapped_root_value(language, tree, root):
    """Evaluate a transposed root using its own operator and both child values."""
    slots = root.clamp_min(0)
    sides = STMChunks.gather(tree[STMChunks.CHILDREN], slots)
    operator = STMChunks.gather(tree[STMChunks.OPERATOR], slots)
    values = tree[STMChunks.BUFFER]
    result = STMChunks.gather(values, slots)
    children = STMChunks.gather(values, sides.clamp_min(0))
    layer = language.language_layer.operation_layer
    symbols = language.parts_of_speech._operation_symbols
    table = language._parse_binary_operators
    if not table.numel() or not symbols.numel():
        return result
    concepts = symbols.to(root.device)[table.to(root.device)]
    for i, (rule, adapter) in enumerate(zip(language._compose_binary_rules, layer.ops, strict=True)):
        if layer.pair_rewrites[i] or layer.bind_rules[i] or rule.method_name == 'compound':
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
    values, computed = evaluate(language, tree)
    result = list(tree)
    result[STMChunks.BUFFER] = torch.where(computed[..., None], values.to(tree[STMChunks.BUFFER]), tree[STMChunks.BUFFER])
    return tuple(result)
