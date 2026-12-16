"""The STM tree computed at once (item 1.4; Alec, 2026-12-04).

The tree is not reduced: leaves hold values, every operator applied is a
node, and meaning is a computation over the tree. ``TreeEvaluation.evaluate``
computes every node from the leaves up. Here it is checked equal to the
value each rule stores on its node when it is taken, on trees of words
pushed and rules taken in place; a leaf changed after the tree was built
changes what is computed over it and nothing else; and a computed node's
gradient reaches its leaves.
"""
import pytest
import torch

from Memory import STMChunks as C
from TreeEvaluation import evaluate, kernels


@pytest.fixture(scope='module')
def built(tmp_path_factory):
    from _pytest.monkeypatch import MonkeyPatch
    from test_item17_places import model_for
    patch = MonkeyPatch()
    model = model_for(tmp_path_factory.mktemp('evaluation'), patch)
    yield model
    model.End()
    patch.undo()


def operators(language):
    """Each compose rule with a kernel, by name: its operator and arity."""
    layer = language.language_layer.operation_layer
    found = {}
    for arity, rules, adapters in ((2, language._compose_binary_rules, layer.ops),
                                   (1, language._compose_unary_rules, layer.unary_ops)):
        for rule, adapter in zip(rules, adapters, strict=True):
            found[rule.method_name] = (adapter.gl, arity)
    names = {name for _, _, _, name in kernels(language)}
    return {name: entry for name, entry in found.items() if name in names}


def grow(language, generator, *, rows=2, words=6, steps=14, leaves=None):
    """A tree of ``words`` pushes and rules taken in place at random, each
    where the vine has what it reads. Returns the tree and the rules taken."""
    stores = language.operator_stores
    width = language.language_layer.operation_layer.d_model
    available = operators(language)
    binary = sorted(name for name, (_, arity) in available.items() if arity == 2)
    unary = sorted(name for name, (_, arity) in available.items() if arity == 1)
    tree = C.empty(rows, 8, width, nodes=64)
    taken, pushed = [], 0
    every = torch.ones(rows, dtype=torch.bool)
    for step in range(steps):
        depth = int(tree[C.DEPTH][0])
        draw = float(torch.rand((), generator=generator))
        if pushed < words and (depth < 2 or draw < .4):
            value = (torch.rand(rows, width, generator=generator) if leaves is None else leaves[pushed])
            tree, _ = C.deposit(tree, value, every, order=0)
            pushed += 1
            taken.append('push')
            continue
        pool = binary if depth >= 2 and draw < .8 else unary
        name = pool[int(torch.randint(0, len(pool), (1,), generator=generator))]
        stores.open(tree)
        try:
            with torch.no_grad():
                written = available[name][0]()
        finally:
            tree = stores.close()
        assert bool(written.all()), name
        taken.append(name)
    return tree, taken


def test_every_rule_with_a_kernel_names_a_concept(built):
    table = kernels(built.languageSpace)
    names = [name for _, _, _, name in table]
    print('kernels', names)
    assert len(names) == len(set(names)) >= 10
    assert len({concept for concept, _, _, _ in table}) == len(table)
    # bind's referent and compound's cases are not functions of their children.
    assert not {'bind', 'compound', 'swap'} & set(names)


def test_the_tree_computed_at_once_equals_what_each_rule_stored(built):
    language = built.languageSpace
    generator = torch.Generator().manual_seed(4)
    used = set()
    for trial in range(8):
        tree, taken = grow(language, generator)
        used.update(taken)
        with torch.no_grad():
            value, computed = evaluate(language, tree)
        held = C.held(tree)
        rule = held & (tree[C.CHILDREN][..., 0] >= 0)
        # Every rule's node is computed, and no leaf.
        assert torch.equal(computed, rule), (trial, taken)
        stored = tree[C.BUFFER]
        torch.testing.assert_close(value[held], stored[held], rtol=0, atol=0)
    print('rules taken', sorted(used - {'push'}))
    assert len(used) >= 8


def test_a_leaf_changed_changes_what_is_computed_over_it_and_nothing_else(built):
    language = built.languageSpace
    width = language.language_layer.operation_layer.d_model
    seed = 5
    first = [torch.rand(2, width, generator=torch.Generator().manual_seed(100 + i)) for i in range(6)]
    tree, taken = grow(language, torch.Generator().manual_seed(seed), leaves=first)
    # The same rules over leaves of which one differs: the tree that would
    # have been built with it.
    second = [value.clone() for value in first]
    second[0] = second[0] + .25
    rebuilt, again = grow(language, torch.Generator().manual_seed(seed), leaves=second)
    assert again == taken and torch.equal(tree[C.CHILDREN], rebuilt[C.CHILDREN])
    held = C.held(tree)
    leaf = held & (tree[C.CHILDREN][..., 0] < 0)
    changed = torch.where(leaf[..., None], rebuilt[C.BUFFER], tree[C.BUFFER])
    with torch.no_grad():
        value, _ = evaluate(language, tree, leaves=changed)
    torch.testing.assert_close(value[held], rebuilt[C.BUFFER][held], rtol=0, atol=0)
    # The nodes that differ are the changed leaf and the nodes over it.
    differs = (value != tree[C.BUFFER]).any(-1) & held
    over = leaf & (rebuilt[C.BUFFER] != tree[C.BUFFER]).any(-1)
    children = tree[C.CHILDREN]
    for _ in range(held.shape[1]):
        under = over.gather(1, children.clamp_min(0).flatten(1)).reshape(children.shape) & (children >= 0)
        over = over | (held & under.any(-1))
    assert bool((differs & ~over).sum() == 0)
    assert bool(differs.any())


def test_a_computed_node_gives_its_gradient_to_its_leaves(built):
    language = built.languageSpace
    tree, taken = grow(language, torch.Generator().manual_seed(6), rows=1)
    held = C.held(tree)
    leaf = held & (tree[C.CHILDREN][..., 0] < 0)
    leaves = tree[C.BUFFER].clone().requires_grad_()
    value, computed = evaluate(language, tree, leaves=leaves)
    assert bool(computed.any())
    end = int(C.at(tree)[0])
    value[0, end].sum().backward()
    reached = leaves.grad.abs().sum(-1) > 0
    print('rules', taken, 'leaves reached', int(reached.sum()), 'of', int(leaf.sum()))
    # Only leaves receive it, and one at least under the end of the vine.
    assert bool((reached & ~leaf).sum() == 0)
    if bool(computed[0, end]):
        assert bool(reached.any())


def test_a_sentence_read_by_the_model_is_computed_as_its_rules_stored_it(tmp_path, monkeypatch):
    """On the lesson of a determiner and a noun, read by the model with its
    journal: every rule taken leaves a node that names its operator, and the
    tree computed at once holds at each rule's node the value the rule
    stored there."""
    from test_item17_fragments import taught_lower
    from taught_cut import taught_cut
    # The cut is taught on a separate grammar. Record only the sentence
    # model's trees so every recorded operator belongs to its evaluator.
    taught_cut()
    seen = []
    name = C.name_operator

    def recorded(state, choice):
        out = name(state, choice)
        if bool(choice.applied.any()):
            seen.append(tuple(value.detach().clone() for value in out))
        return out
    monkeypatch.setattr(C, 'name_operator', staticmethod(recorded))
    model, _ = taught_lower(tmp_path, monkeypatch, passes=2)
    try:
        language = model.languageSpace
        names = {concept: name_ for concept, _, _, name_ in kernels(language)}
        taken, checked = set(), 0
        assert seen, 'the lesson took no rule'
        for tree in seen:
            with torch.no_grad():
                value, computed = evaluate(language, tree)
            held = C.held(tree)
            rule = held & (tree[C.CHILDREN][..., 0] >= 0)
            # Every rule's node names its operator.
            assert bool((tree[C.OPERATOR][rule] >= 0).all())
            taken.update(names.get(int(o), int(o)) for o in tree[C.OPERATOR][rule].tolist())
            torch.testing.assert_close(value[computed], tree[C.BUFFER][computed], rtol=0, atol=0)
            checked += int(computed.sum())
        print(dict(rules_applied=len(seen), operators=sorted(map(str, taken)), nodes_checked=checked))
        assert 'lower' in taken and checked >= len(seen)
    finally:
        model.End(); model.symbolSpace.soft_reset()


def test_the_walk_without_reads_computes_the_same_tree_and_gradient(built):
    """An accelerator walks the tree in fixed shapes: the same nodes, values
    and leaf gradients as the walk that reads, for random trees."""
    from HostReads import accelerator_rules
    language = built.languageSpace
    generator = torch.Generator().manual_seed(int(torch.randint(2**31, ())))
    for _ in range(3):
        tree, taken = grow(language, generator)
        assert any(name != 'push' for name in taken)
        found = []
        for fixed in (False, True):
            leaves = tree[C.BUFFER].detach().clone().requires_grad_()
            if fixed:
                with accelerator_rules():
                    values, computed = evaluate(language, tree, leaves=leaves)
            else:
                values, computed = evaluate(language, tree, leaves=leaves)
            gradient, = torch.autograd.grad((values * C.held(tree)[..., None]).square().sum(), leaves)
            found.append((values.detach(), computed, gradient))
        (values, computed, gradient), (fixed_values, fixed_computed, fixed_gradient) = found
        assert computed.any() and torch.equal(computed, fixed_computed)
        torch.testing.assert_close(fixed_values, values)
        torch.testing.assert_close(fixed_gradient, gradient)
