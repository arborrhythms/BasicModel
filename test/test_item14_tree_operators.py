"""``next`` and ``drop`` are taken by a round of the one loop (Alec,
2026-12-06). ``act`` reads the root of a row's STM tree, the head of its
vine; ``drop`` removes the root; ``next`` is push(drop), the root put at the
end of the vine, so that acting on the root and taking ``next`` goes through
a vine in order. Each is an action of the round's choice after ``push``.
``act`` taken by a round paints the root's readings on the row's one output,
which is what the answer is made from at the end; a row that never acts has
the whole tree painted at its close."""
import torch

from Memory import STMChunks as C


#: What each path's output was painted from, as its looks ended.
painted = []


def supplied(model, monkeypatch, after):
    """Supply each round's operator: ``attend`` while a word is left, the
    ``push`` of each unit at the round after it, then the tree operators
    named in ``after`` one a round, then ``done``. Returns the tree as each
    round's choice read it."""
    from SentenceLooks import Looks
    from reading_fixtures import push_action, pushing
    chooser = model._stm_reducer()
    choose_look, choose_round = chooser.choose_look, Looks._choose_round
    left, trees = list(after), []
    painted.clear()
    names = model.languageSpace.TREE_OPERATORS

    def round_choice(key, can_attend, **options):
        push = pushing(chooser, options, can_attend)
        action = torch.where(push, push_action(chooser, options), torch.where(can_attend, 0, 1))
        if not bool(push.any() | can_attend.any()) and left:
            name = left.pop(0)
            assert bool(options['tree_open'][:, names.index(name)].all()), name
            action = torch.full_like(action, push_action(chooser, options) + 1 + names.index(name))
        options['replay_action'] = action
        return choose_look(key, can_attend, **options)

    def recorded(self, state, rounds, inputs, held_stack, *args, **kwargs):
        trees.append(held_stack)
        return choose_round(self, state, rounds, inputs, held_stack, *args, **kwargs)
    end = Looks.end

    def ended(self):
        result = end(self)
        painted.append(self.output_readings())
        return result
    monkeypatch.setattr(chooser, 'choose_look', round_choice)
    monkeypatch.setattr(Looks, '_choose_round', recorded)
    monkeypatch.setattr(Looks, 'end', ended)
    return trees


def read(tmp_path, monkeypatch, after):
    from taught_cut import install, taught_cut
    from test_item18_expect import lesson, read
    # The taught cut: each word of the sentence is a unit of its own.
    cut = taught_cut()
    model = install(lesson(tmp_path, monkeypatch, 'attend done push next drop act'), cut)
    try:
        # Each word is known before the sentence is read: a leaf holds its
        # word's percepts.
        from test_item17_places import nominate
        nominate(model, ('alpha', 'gamma', 'beta', 'alpha gamma beta'))
        trees = supplied(model, monkeypatch, after)
        with torch.no_grad():
            read(model, 'alpha gamma beta')
        return trees
    finally:
        model.End()


def leaves(tree):
    """The slots of row 0's leaves in the vine's order."""
    return [slot for slot in C.leaf_order(tree)[0].tolist() if slot >= 0]


def test_next_taken_by_a_round_puts_the_root_at_the_end(tmp_path, monkeypatch):
    trees = read(tmp_path, monkeypatch, ['next'])
    before, after = trees[-2], trees[-1]
    order = leaves(before)
    assert len(order) == 3
    assert leaves(after) == order[1:] + order[:1]
    assert int(C.root(after)[0]) == order[1]


def test_drop_taken_by_a_round_removes_the_root(tmp_path, monkeypatch):
    trees = read(tmp_path, monkeypatch, ['next', 'drop'])
    before, after = trees[-2], trees[-1]
    order = leaves(before)
    assert leaves(after) == order[1:]
    assert int(after[C.DEPTH][0]) == 2


def filled(readings):
    """Row 0's painted readings: the percept rows of each filled column."""
    percepts = readings[0][0]
    return [tuple(column.tolist()) for column in percepts if bool((column >= 0).any())]


def of(tree, slot):
    return tuple(tree[C.PERCEPTS][0, slot].tolist())


def test_a_row_that_never_acts_has_its_whole_tree_painted_at_the_close(tmp_path, monkeypatch):
    trees = read(tmp_path, monkeypatch, [])
    order = leaves(trees[-1])
    assert len(order) == 3
    assert sorted(filled(painted[-1])) == sorted(of(trees[-1], slot) for slot in order)


def test_act_taken_by_a_round_paints_the_root_alone(tmp_path, monkeypatch):
    trees = read(tmp_path, monkeypatch, ['act'])
    before, after = trees[-2], trees[-1]
    root = int(C.root(before)[0])
    assert filled(painted[-1]) == [of(before, root)]
    # The root is read, not removed.
    assert leaves(after) == leaves(before)


def test_act_then_next_then_act_paints_two_entries_in_turn(tmp_path, monkeypatch):
    trees = read(tmp_path, monkeypatch, ['act', 'next', 'act'])
    order = leaves(trees[-4])
    assert filled(painted[-1]) == [of(trees[-4], order[0]), of(trees[-4], order[1])]
