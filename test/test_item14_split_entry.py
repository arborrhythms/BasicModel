"""A reverse rule's split of the oldest STM entry (plan
``doc/plans/2026-12-08-single-loop-read-think-write.md``, stage 2).

A reverse rule "uses the oldest entry and leaves its two parts in its place,
first part oldest" (todo, Claude's reading of Alec's single loop). Its parts
come from the learned inverse, also on an entry the tree composed itself
(Alec, 2026-12-08: "The learned inverse"), the same Sigma/Pi operators the
compose face runs ("all of those operators are just sigmas/pis and their
inverses within the tree"). Later ``act``s speak the parts oldest first.
"""
from types import SimpleNamespace

import torch

from Memory import STMChunks as C

WIDTH = 8


def empty(batch=2):
    return C.empty(batch, 8, WIDTH)


def word(token, batch=2):
    value = torch.zeros(batch, WIDTH)
    value[:, token % WIDTH] = token
    return value


def push(state, token, gate):
    return C.deposit(state, word(token, len(gate)), gate, order=token)[0]


def entries(state, row=0):
    """Row ``row``'s vine from the head: each entry's value."""
    return [state[C.BUFFER][row, node] for node in C.vine(state)[row].tolist() if node >= 0]


def three(gate=None):
    gate = torch.tensor([True, True]) if gate is None else gate
    state = empty()
    for token in (10, 11, 12):
        state = push(state, token, gate)
    return state


def parts(batch=2, first=1., second=2.):
    return torch.full((batch, WIDTH), first), torch.full((batch, WIDTH), second)


def test_a_split_leaves_its_parts_in_the_roots_place_first_part_oldest():
    state = three()
    left, right = parts()
    split = C.split(state, torch.tensor([True, True]), left, right, torch.tensor([True, True]))
    for row in range(2):
        values = entries(split, row)
        assert len(values) == 4 and int(split[C.DEPTH][row]) == 4
        assert torch.equal(values[0], left[row]) and torch.equal(values[1], right[row])
        # The entries after the root keep their order, after the parts.
        assert [int(v.abs().amax()) for v in values[2:]] == [11, 12]
        # The parts are leaves with no percepts and no operator; the root
        # and what was under it are gone.
        for node in C.vine(split)[row, :2].tolist():
            assert int(split[C.CHILDREN][row, node, 0]) == -1
            assert bool((split[C.PERCEPTS][row, node] < 0).all())
            assert int(split[C.OPERATOR][row, node]) == -1
        assert int(C.held(split)[row].sum()) == 4


def test_a_unary_split_leaves_one_part_in_the_roots_place():
    state = three()
    left, right = parts()
    split = C.split(state, torch.tensor([True, True]), left, right, torch.tensor([False, False]))
    values = entries(split)
    assert len(values) == 3 and torch.equal(values[0], left[0])
    assert [int(v.abs().amax()) for v in values[1:]] == [11, 12]


def test_a_split_of_the_only_entry():
    gate = torch.tensor([True, True])
    state = push(empty(), 10, gate)
    left, right = parts()
    split = C.split(state, gate, left, right, gate)
    values = entries(split)
    assert len(values) == 2 and torch.equal(values[0], left[0]) and torch.equal(values[1], right[0])


def test_an_empty_tree_is_unchanged():
    state = empty()
    left, right = parts()
    split = C.split(state, torch.tensor([True, True]), left, right, torch.tensor([True, True]))
    for before, after in zip(state, split):
        assert torch.equal(before, after)


def test_rows_gated_off_are_untouched():
    state = three()
    left, right = parts()
    split = C.split(state, torch.tensor([False, True]), left, right, torch.tensor([True, True]))
    for before, after in zip(state, split):
        assert torch.equal(before[0], after[0])
    assert len(entries(split, 1)) == 4


def test_a_full_vine_is_not_split():
    gate = torch.tensor([True, True])
    state = empty()
    for token in range(20, 28):
        state = push(state, token, gate)
    left, right = parts()
    split = C.split(state, gate, left, right, gate)
    for before, after in zip(state, split):
        assert torch.equal(before, after)


def test_two_splits_then_acts_speak_in_surface_order():
    """Split the root into (a, b), then a into (a1, a2): the vine reads a1,
    a2, b, then the rest; each ``act`` takes the root."""
    gate = torch.tensor([True, True])
    state = three()
    a, b = parts(first=1., second=2.)
    state = C.split(state, gate, a, b, gate)
    a1, a2 = parts(first=3., second=4.)
    state = C.split(state, gate, a1, a2, gate)
    spoken = []
    for _ in range(5):
        spoken.append(float(state[C.BUFFER][0, C.root(state)[0]].amax()))
        state = C.dequeue(state, gate)
    assert spoken == [3., 4., 2., 11., 12.]


def tree_with(language, rule, gate, a, b):
    """Two entries composed by the forward rule ``rule`` of ``language``:
    the node a binary rule leaves, with the two it read under it."""
    op = language._generate_binary_ops[rule]
    state = C.empty(len(gate), 8, a.shape[-1])
    state = C.deposit(state, a, gate)[0]
    state = C.deposit(state, b, gate)[0]
    batch = len(gate)
    choice = SimpleNamespace(applied=gate, kind=torch.full((batch,), 1), position=torch.zeros(batch, dtype=torch.long),
                             candidate=getattr(op, 'gl', op).compose(a, b), order=None, head_role=None,
                             stack_arity=torch.full((batch,), 2), identity=None, chunk=None)
    return C.apply_choice(state, choice)


def test_a_composed_entry_is_split_by_its_rules_learned_inverse(tmp_path, monkeypatch):
    """Compose two entries with a forward rule, then split the node with that
    rule's reverse face. The parts are what the learned inverse gives, not the
    children the tree kept; gradients reach the inverse's parameters and the
    split entry's value."""
    from SentenceLooks import split_entry
    from test_item18_expect import lesson
    model = lesson(tmp_path, monkeypatch)
    try:
        language = model.languageSpace
        names = [rule.method_name for rule in language._generate_binary_rules]
        rule = names.index('surface')
        op = language._generate_binary_ops[rule]
        width = int(language._generate_policy_width)
        gate = torch.tensor([True, False])
        a = torch.rand(2, width) * .8 + .1
        b = torch.rand(2, width) * .8 + .1
        state = tree_with(language, rule, torch.tensor([True, True]), a, b)
        composed = C.root(state)
        assert int(state[C.CHILDREN][0, composed[0], 0]) >= 0
        value = state[C.BUFFER].detach().clone().requires_grad_(True)
        state = (value, *state[1:])
        choice = torch.full((2,), rule)
        split = split_entry(language, state, gate, choice)
        # Row 0: two leaves stand where the composed node stood; row 1, gated
        # off, holds its composed node as it did.
        first, second = C.vine(split)[0, :2].tolist()
        assert int(split[C.DEPTH][0]) == 2 and int(split[C.DEPTH][1]) == 1
        assert int(C.held(split)[0].sum()) == 2
        assert int(split[C.CHILDREN][0, first, 0]) == -1 and int(split[C.CHILDREN][0, second, 0]) == -1
        assert torch.equal(split[C.BUFFER][1], state[C.BUFFER][1].detach())
        # The parts are the learned inverse's, computed from the entry's
        # value as the generate walk's reverse step computes them, and not
        # the two children the tree kept.
        with torch.no_grad():
            parent = state[C.BUFFER][:, composed[0]]
            marker, content = language.reverse_binary_step(
                parent, torch.zeros(2, dtype=torch.long), gate, ops=(op,))
        assert torch.allclose(split[C.BUFFER][0, first], marker[0])
        assert torch.allclose(split[C.BUFFER][0, second], content[0])
        assert not (torch.allclose(split[C.BUFFER][0, first], a[0])
                    and torch.allclose(split[C.BUFFER][0, second], b[0]))
        # Differentiable through the parts: to the entry's value and to the
        # inverse network's own weights.
        (split[C.BUFFER][0, first].sum() + split[C.BUFFER][0, second].sum()).backward()
        assert value.grad is not None and bool(value.grad[0, composed[0]].ne(0).any())
        assert bool(value.grad[1].eq(0).all())
        prior = getattr(op, 'gl', op).marker_prior
        assert any(p.grad is not None and bool(p.grad.ne(0).any()) for p in prior.parameters())
    finally:
        model.End()


def test_a_unary_reverse_rule_splits_into_one_part(tmp_path, monkeypatch):
    from SentenceLooks import split_entry
    from test_item18_expect import lesson
    model = lesson(tmp_path, monkeypatch)
    try:
        language = model.languageSpace
        R2 = len(language._generate_binary_ops)
        names = [rule.method_name for rule in language._generate_unary_rules]
        rule = names.index('not')
        width = int(language._generate_policy_width)
        gate = torch.tensor([True, True])
        state = C.empty(2, 8, width)
        for value in (torch.rand(2, width) * .8 + .1, torch.rand(2, width) * .8 + .1):
            state = C.deposit(state, value, gate)[0]
        later = state[C.BUFFER][0, C.vine(state)[0, 1]].clone()
        split = split_entry(language, state, gate, torch.full((2,), R2 + rule))
        assert int(split[C.DEPTH][0]) == 2
        values = entries(split)
        assert torch.equal(values[1], later)
        root = state[C.BUFFER][:, C.root(state)[0]]
        expected = language.generate_unary_step(root, torch.zeros(2, dtype=torch.long), gate,
                                                ops=(language._generate_unary_ops[rule],))
        assert torch.allclose(values[0], expected[0])
    finally:
        model.End()
