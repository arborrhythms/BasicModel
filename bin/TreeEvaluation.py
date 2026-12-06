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

from Memory import STMChunks


def kernels(language):
    """Each compose rule that computes its node from its children:
    ``(concept, arity, adapter, name)``; ``concept`` is the operator's
    concept, the value a node's ``OPERATOR`` holds."""
    layer = language.language_layer.operation_layer
    found = []
    one = torch.zeros(1, dtype=torch.long)
    for kind, rules, adapters in ((1, language._compose_binary_rules, layer.ops),
                                  (2, language._compose_unary_rules, layer.unary_ops)):
        for place, (rule, adapter) in enumerate(zip(rules, adapters, strict=True)):
            if kind == 1 and (layer.pair_rewrites[place] or layer.bind_rules[place]):
                continue
            if rule.method_name == 'compound':
                continue
            concept = int(language.operator_concept(one + kind, one + place)[0])
            if concept >= 0:
                found.append((concept, 3 - kind, adapter, rule.method_name))
    return found


def evaluate(language, tree, *, leaves=None):
    """``[B, C, D]``: every node's value computed from the leaves up, and
    ``[B, C]`` where a node was computed (a rule's node whose operator has a
    kernel). ``leaves`` ``[B, C, D]`` gives the leaves' values in place of
    the tree's own (``BUFFER``); the gradient of a computed node reaches the
    leaves it stands over. A round computes every node whose children are
    known, so the rounds are the tree's height."""
    value = tree[STMChunks.BUFFER] if leaves is None else leaves
    children, operator = tree[STMChunks.CHILDREN], tree[STMChunks.OPERATOR]
    left, right = children[..., 0], children[..., 1]
    held = STMChunks.held(tree)
    table = kernels(language)
    concepts = torch.tensor([entry[0] for entry in table], dtype=torch.long, device=operator.device)
    computable = held & (left >= 0) & (operator[..., None] == concepts).any(-1) if len(table) else torch.zeros_like(held)
    # A leaf, and a node no kernel computes, is known as it stands.
    known = held & ~computable
    out = value
    computed = torch.zeros_like(held)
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
                made = adapter(first, out[row, right[row, node]][:, None])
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


def compiled(language, tree):
    """``tree`` computed at ``done``: every node a kernel computes holds its
    value from the leaves up (:func:`evaluate`). In the loop ``interpret``
    made its node and computed nothing; here it is computed, and each node
    over it again from what it now holds."""
    values, computed = evaluate(language, tree)
    result = list(tree)
    result[STMChunks.BUFFER] = torch.where(computed[..., None], values.to(tree[STMChunks.BUFFER]), tree[STMChunks.BUFFER])
    return tuple(result)
