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


def module(language, name):
    """The module of the generate face ``name`` and its index in a split's
    ``choice`` (binary faces first, then unary)."""
    rules = [*language._generate_binary_rules, *language._generate_unary_rules]
    ops = [*language._generate_binary_ops, *language._generate_unary_ops]
    index = [rule.method_name for rule in rules].index(name)
    return getattr(ops[index], 'gl', ops[index]), index


def reversed_by(op, parent):
    """What the module's own ``.reverse()`` gives of ``parent``, on the
    content its forward composes (``content_operand``)."""
    return op.reverse(op.content_operand(parent) if hasattr(op, 'content_operand') else parent)


def unchanged(before, after, row):
    for old, new in zip(before, after):
        assert torch.equal(old[row].detach(), new[row].detach())


def composed(model, name):
    """Row 0 and row 1 each hold one node the binary rule ``name`` composed
    of two random entries; the tree with its value a leaf of the graph."""
    language = model.attention.control
    op, rule = module(language, name)
    width = int(language._concept_width)
    a = torch.rand(2, width) * .8 + .1
    b = torch.rand(2, width) * .8 + .1
    state = tree_with(language, rule, torch.tensor([True, True]), a, b)
    assert int(state[C.CHILDREN][0, C.root(state)[0], 0]) >= 0
    value = state[C.BUFFER].detach().clone().requires_grad_(True)
    return (value, *state[1:]), value, op, rule, (a, b)


def test_a_composed_entry_is_split_by_its_modules_own_reverse(tmp_path, monkeypatch):
    """Compose two entries with a forward rule, then split the node with
    ``.reverse()`` of the module whose ``.forward()`` composed it (Alec,
    2026-12-08: "so we need to call .reverse() on the graph"). The parts are
    what that reverse gives of the entry's value, not the children the tree
    kept ("The learned inverse"); gradients reach the module's parameters and
    the split entry's value."""
    from SentenceAttends import split_entry
    from test_item18_expect import lesson
    model = lesson(tmp_path, monkeypatch)
    try:
        language = model.attention.control
        state, value, op, rule, (a, b) = composed(model, 'surface')
        root = C.root(state)
        gate = torch.tensor([True, False])
        # A built model is off the tape (local learning). The reverse's own
        # derivative is taken on a tape of this test's.
        op.requires_grad_(True)
        split = split_entry(language, state, gate, torch.full((2,), rule))
        # Row 0: two leaves stand where the composed node stood; row 1, gated
        # off, holds its composed node as it did.
        first, second = C.vine(split)[0, :2].tolist()
        assert int(split[C.DEPTH][0]) == 2 and int(C.held(split)[0].sum()) == 2
        assert int(split[C.CHILDREN][0, first, 0]) == -1 and int(split[C.CHILDREN][0, second, 0]) == -1
        unchanged(state, split, 1)
        with torch.no_grad():
            marker, content = reversed_by(op, state[C.BUFFER][:, root[0]])
        assert torch.allclose(split[C.BUFFER][0, first], marker[0])
        assert torch.allclose(split[C.BUFFER][0, second], content[0])
        for part in (first, second):
            assert bool(split[C.BUFFER][0, part].ne(0).any())
        assert not (torch.allclose(split[C.BUFFER][0, first], a[0])
                    and torch.allclose(split[C.BUFFER][0, second], b[0]))
        # Differentiable through the parts: to the entry's value and to the
        # module's own weights.
        (split[C.BUFFER][0, first].sum() + split[C.BUFFER][0, second].sum()).backward()
        assert value.grad is not None and bool(value.grad[0, root[0]].ne(0).any())
        assert bool(value.grad[1].eq(0).all())
        assert any(p.grad is not None and bool(p.grad.ne(0).any()) for p in op.marker_prior.parameters())
    finally:
        model.End()


def test_the_split_does_not_use_the_generate_walk(tmp_path, monkeypatch):
    """The split is the graph's reverse alone: the generate walk's inverse
    (``Generative.selected_inverse``) and its reverse step are never run."""
    import Generative
    from SentenceAttends import split_entry
    from test_item18_expect import lesson
    model = lesson(tmp_path, monkeypatch)
    try:
        language = model.attention.control

        def walked(*args, **kwargs):
            raise AssertionError('the split ran the generate walk')
        monkeypatch.setattr(Generative, 'selected_inverse', walked)
        monkeypatch.setattr(type(language), 'reverse_binary_step', walked)
        monkeypatch.setattr(type(language), 'generate_unary_step', walked)
        state, value, op, rule, _ = composed(model, 'surface')
        with torch.no_grad():
            expected = reversed_by(op, state[C.BUFFER][:, C.root(state)[0]])
        split = split_entry(language, state, torch.tensor([True, True]), torch.full((2,), rule))
        for row in range(2):
            first, second = C.vine(split)[row, :2].tolist()
            assert torch.allclose(split[C.BUFFER][row, first], expected[0][row])
            assert torch.allclose(split[C.BUFFER][row, second], expected[1][row])
    finally:
        model.End()


def test_implies_splits_by_its_balanced_reverse(tmp_path, monkeypatch):
    """``implies`` composes the mean of its operands; its reverse gives two
    equal parts that compose back to the entry, with no bank."""
    from SentenceAttends import split_entry
    from test_item18_expect import lesson
    model = lesson(tmp_path, monkeypatch)
    try:
        state, value, op, rule, _ = composed(model, 'implies')
        parent = state[C.BUFFER][:, C.root(state)[0]].detach()
        split = split_entry(model.attention.control, state, torch.tensor([True, True]), torch.full((2,), rule))
        expected = reversed_by(op, parent)
        for row in range(2):
            first, second = C.vine(split)[row, :2].tolist()
            left, right = split[C.BUFFER][row, first], split[C.BUFFER][row, second]
            assert torch.allclose(left, expected[0][row]) and torch.allclose(right, expected[1][row])
            assert bool(left.ne(0).any()) and bool(right.ne(0).any())
            assert torch.allclose(op.compose(left[None], right[None])[0], op.content_operand(parent[row:row + 1])[0])
        split[C.BUFFER][0, C.vine(split)[0, 0]].sum().backward()
        assert bool(value.grad[0].ne(0).any())
    finally:
        model.End()


# The binary faces whose module has no reverse without a bank: their forward
# keeps one operand and drops the other (``part``, ``whole``), or folds two
# operands into one many-to-one (the lattice and arithmetic faces).
NO_REVERSE = ('part', 'whole', 'conjunction', 'disjunction', 'add', 'subtract', 'multiply', 'divide')


def test_a_face_with_no_reverse_leaves_the_row_unchanged(tmp_path, monkeypatch):
    """A rule whose module has no ``.reverse()`` without a bank does not
    split: the row stands as it was, and a row in the same batch that chose
    a face with a reverse is split."""
    from SentenceAttends import split_entry
    from test_item18_expect import lesson
    model = lesson(tmp_path, monkeypatch)
    try:
        language = model.attention.control
        _, surface = module(language, 'surface')
        names = [rule.method_name for rule in language._generate_binary_rules]
        for name in NO_REVERSE:
            if name not in names:
                continue
            op, rule = module(language, name)
            state, _, _, _, _ = composed(model, 'surface')
            split = split_entry(language, state, torch.tensor([True, True]), torch.tensor([rule, surface]))
            unchanged(state, split, 0)
            assert int(split[C.DEPTH][1]) == 2
    finally:
        model.End()


def test_a_unary_reverse_rule_splits_into_one_part(tmp_path, monkeypatch):
    """A unary face with a reverse leaves one part, its module's reverse of
    the entry's value; one with none (``non`` discards the evidence)
    leaves the row unchanged."""
    from SentenceAttends import split_entry
    from test_item18_expect import lesson
    model = lesson(tmp_path, monkeypatch)
    try:
        language = model.attention.control
        width = int(language._concept_width)
        gate = torch.tensor([True, True])
        names = [rule.method_name for rule in language._generate_unary_rules]
        for name in names:
            op, rule = module(language, name)
            state = C.empty(2, 8, width)
            for value in (torch.rand(2, width) * .8 + .1, torch.rand(2, width) * .8 + .1):
                state = C.deposit(state, value, gate)[0]
            later = state[C.BUFFER][0, C.vine(state)[0, 1]].clone()
            split = split_entry(language, state, gate, torch.full((2,), rule))
            if name == 'non':
                unchanged(state, split, 0)
                unchanged(state, split, 1)
                continue
            assert int(split[C.DEPTH][0]) == 2, name
            values = entries(split)
            assert torch.equal(values[1], later)
            from Intensions import Intension, collapse_edge
            expected = reversed_by(op, state[C.BUFFER][:, C.root(state)[0]])
            assert torch.allclose(values[0], collapse_edge(expected)[0]), name
            if isinstance(expected, Intension):
                actual = C.parse_read(split[C.INTENSION], C.root(split))
                assert torch.equal(actual, expected.packed()), name
    finally:
        model.End()


def test_reference_faces_split_composed_root_into_one_leaf(tmp_path, monkeypatch):
    from SentenceAttends import split_entry
    from test_item18_expect import lesson
    model = lesson(tmp_path, monkeypatch)
    try:
        language = model.attention.control
        state, _, _, _, _ = composed(model, 'surface')
        gate = torch.tensor([True, False])
        for name in ('symbolize', 'interpret'):
            _, index = module(language, name)
            split = split_entry(language, state, gate, torch.full((2,), index))
            root = C.root(split)[0]
            assert (split[C.CHILDREN][0, root] == -1).all()
            torch.testing.assert_close(split[C.BUFFER][0, root], entries(state)[0])
            unchanged(state, split, 1)
    finally:
        model.End()


def test_interpret_split_recovers_the_unique_word_of_a_seated_object(tmp_path, monkeypatch):
    from order_fixtures import force_order
    from SentenceAttends import split_entry
    from test_item17_places import nominate
    from test_item18_expect import lesson
    model = lesson(tmp_path, monkeypatch, 'look symbolize interpret')
    try:
        nominate(model, ('a',))
        owner = model._concept_owner()
        word_id = owner.interpret.word_for_form('a')
        assert word_id is not None
        obj = owner.new_concept()
        force_order(owner, obj, 2)
        assert owner.interpret.define(word_id, obj)
        store = owner._concept_allocator.layer(0)
        word_row, object_row = store.concept_rows(torch.tensor([word_id, obj]))
        form_width = owner.similarity_codebook.mereology.percept_event_width
        expected = owner.similarity_codebook.lookup_rows(word_row)[..., :form_width].reshape(-1)
        width = int(model.attention.control._concept_width)
        parent = torch.rand(1, width)
        assert not torch.allclose(parent[0, :form_width], expected)
        gate = torch.tensor([True])
        state, _ = C.deposit(C.empty(1, 8, width), parent, gate, row=object_row)
        _, choice = module(model.attention.control, 'interpret')
        split = split_entry(model.attention.control, state, gate, torch.tensor([choice]))
        recovered, = entries(split)
        torch.testing.assert_close(recovered[:form_width], expected)
        torch.testing.assert_close(recovered[form_width:], parent[0, form_width:])
    finally:
        model.End()


def test_round_menu_exposes_reverse_rules_and_compiled_act_flag(tmp_path, monkeypatch):
    from SentenceAttends import Attends, split_entry
    from taught_cut import install, taught_cut
    from test_item17_places import nominate
    from test_item18_expect import lesson, read
    from reading_fixtures import push_action, pushing, use_eager_reading
    use_eager_reading(monkeypatch)
    # The reverse offered is one the typed order contract admits at a root
    # of order zero (OrderContract.reverse_menu, eaeed6868d): a lowering,
    # whose forward image holds order zero; a lift's does not.
    model = install(lesson(tmp_path, monkeypatch, 'look done lower_unary'), taught_cut())
    try:
        language = model.attention.control
        layer = model._stm_reducer()
        total_generate = len(language._generate_binary_ops) + len(language._generate_unary_ops)
        assert int(layer._reverse_menu_columns.numel()) == total_generate

        key = torch.randn(2, layer.d_model)
        can = torch.ones(2, dtype=torch.bool)
        rev_open = torch.zeros(2, total_generate, dtype=torch.bool)
        rev_open[:, 0] = True
        replay_col = 2 + len(layer.fragment_kinds)
        choice = layer.choose_look(key, can, reverse_open=rev_open,
                                   replay_action=torch.full((2,), replay_col, dtype=torch.long))
        assert torch.all(choice['reverse'] == 0)
        assert torch.all(choice['tree'] == -1)
        assert torch.all(choice['rule'] == -1)

        # Verify Attends executes split_entry in eager mode when round_reverse_rules is enabled
        # and a reverse column is selected without a tree operator.
        import SentenceAttends
        calls = []
        orig_split = split_entry

        def tracked_split(lang, stm, gate, choice_idx):
            calls.append((gate.clone(), choice_idx.clone()))
            return orig_split(lang, stm, gate, choice_idx)

        monkeypatch.setattr(SentenceAttends, 'split_entry', tracked_split)
        model.round_reverse_rules = True
        nominate(model, ('alpha', 'gamma', 'beta', 'delta'))
        unary_names = [rule.method_name for rule in language._generate_unary_rules]
        unary_rev = len(language._generate_binary_ops) + unary_names.index('lower_unary')
        choose_look = layer.choose_look
        triggered = [False]

        def round_choice(key_in, can_look, **options):
            push = pushing(layer, options, can_look)
            action = torch.where(push, push_action(layer, options), torch.where(can_look, 0, 1))
            if not bool(push.any() | can_look.any()) and not triggered[0]:
                assert options.get('reverse_open') is not None
                assert bool(options['reverse_open'][:, unary_rev].all())
                triggered[0] = True
                offset = push_action(layer, options) + int(layer._push_menu_column.numel()) + options['tree_open'].shape[-1] + unary_rev
                action = torch.full_like(action, offset)
            options['replay_action'] = action
            return choose_look(key_in, can_look, **options)

        monkeypatch.setattr(layer, 'choose_look', round_choice)
        with torch.no_grad():
            read(model, 'alpha gamma beta delta')
        assert triggered[0] and calls
        assert any(bool(g.any()) and int(c[g][0]) == unary_rev for g, c in calls)

        model.attention.control.make_available('act')
        monkeypatch.setattr(torch.compiler, 'is_compiling', lambda: True)
        assert bool(language.motor_output_enabled())
    finally:
        model.End()
