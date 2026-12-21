"""The chooser reads the STM tree in prefix order (item 1.4; Alec, 2026-12-04).

Each node is shown as a row on the grammar's seats: what it is (a leaf's
membership of each formal argument, read from its value; an operator's node
is what its operator gives), what it takes (an operator's arguments), and
flags (operator or not, arguments taken and had, which argument of its
parent, where on the vine). Each operator of the menu reads the tree under
its own attention, by how well each node is what it takes. The read's way in
starts at zero: at its start no score changes; once it is not zero, a rule's
score depends on what stands where in the tree, and its gradient reaches the
read's weights.
"""
import pytest
import torch

import TreeRead
from Memory import STMChunks as C
from TreeRead import FLAGS, menu_seats, node_rows, seat_tables


@pytest.fixture(scope='module')
def built(tmp_path_factory):
    from _pytest.monkeypatch import MonkeyPatch
    from test_item17_places import model_for
    patch = MonkeyPatch()
    model = model_for(tmp_path_factory.mktemp('read'), patch)
    model.languageSpace.parts_of_speech.prepare_values()
    yield model
    model.End()
    patch.undo()


@pytest.fixture(scope='module')
def clause_built(tmp_path_factory):
    """The looks' model with a local grammar declaring the clause rules
    retired from the complete grammar (commit 28e060c45e): ``change``,
    ``verb`` and ``modifier``, compose and generate faces, verbatim."""
    from pathlib import Path
    from _pytest.monkeypatch import MonkeyPatch
    from test_item17_places import model_for
    # S0/S1 removed the commented rules. Declare both faces in this
    # fixture alone so the test is independent of production comments.
    text = (Path(__file__).resolve().parents[1] / 'data' / 'complete.grammar').read_text()
    names = ('change', 'verb', 'modifier')
    for section, face in (('compose', 'O1 = {}(I1, I2)'), ('generate', 'I1, I2 = {}(O1)')):
        rules = ''.join(f'<rule>{face.format(name)}</rule>' for name in names)
        text = text.replace(f'</{section}>', rules + f'</{section}>')
    assert all(text.count(f'= {name}(') == 2 for name in names)
    path = tmp_path_factory.mktemp('clause') / 'clause.grammar'
    path.write_text(text)
    patch = MonkeyPatch()
    model = model_for(path.parent, patch, grammar=path)
    yield model
    model.End()
    patch.undo()


def grown(language, seed=7, rows=2, rules=True):
    """Three words, and with ``rules`` a binary rule over the last two and a
    unary rule over it."""
    stores = language.operator_stores
    layer = language.language_layer.operation_layer
    width = layer.d_model
    generator = torch.Generator().manual_seed(seed)
    tree = C.empty(rows, 8, width, nodes=32)
    every = torch.ones(rows, dtype=torch.bool)
    for _ in range(3):
        tree, _ = C.deposit(tree, torch.rand(rows, width, generator=generator), every, order=0)
    binary = next(a.gl for r, a in zip(language._compose_binary_rules, layer.ops) if r.method_name == 'part')
    unary = next(a.gl for r, a in zip(language._compose_unary_rules, layer.unary_ops) if r.method_name == 'non')
    for operator in ((binary, unary) if rules else ()):
        stores.open(tree)
        try:
            with torch.no_grad():
                operator()
        finally:
            tree = stores.close()
    return tree


def test_each_operator_is_on_the_seats_its_grammar_declares(built):
    language = built.languageSpace
    speech = language.parts_of_speech
    symbols, takes, gives = seat_tables(language)
    assert len(symbols) == len(speech.operations) and takes.shape == gives.shape == (len(symbols), len(speech.arguments))
    for o, name in enumerate(speech.operations):
        taken = [speech.arguments[a] for a in takes[o].nonzero().flatten().tolist()]
        given = [speech.arguments[a] for a in gives[o].nonzero().flatten().tolist()]
        assert taken and all(a.startswith(name + '_argin') for a in taken), name
        assert all(a.startswith(name + '_argout') for a in given), name
    # An operator's arity is the number of seats it takes.
    part, non = speech.operations.index('part'), speech.operations.index('non')
    assert int(takes[part].sum()) == 2 and int(takes[non].sum()) == 1
    seats = menu_seats(language)
    names = language.rule_names
    assert seats.shape == (len(names), len(speech.arguments))
    assert torch.equal(seats[names.index('part')], takes[part])
    # look and done take no argument of the grammar.
    assert not seats[names.index('look')].any() and not seats[names.index('done')].any()


def test_the_tree_is_read_in_prefix_order_each_node_on_its_seats(built):
    language = built.languageSpace
    speech = language.parts_of_speech
    tree = grown(language)
    rows = node_rows(language, tree)
    order = C.prefix(tree)
    held = int(C.held(tree)[0].sum())
    assert held == 5 and rows['valid'][0].tolist() == [True] * 5 + [False] * (order.shape[1] - 5)
    assert rows['is'].shape == rows['takes'].shape == (2, order.shape[1], len(speech.arguments))
    assert rows['flags'].shape == (2, order.shape[1], FLAGS)
    is_operator, taken, had, still_open, first, second, on_vine, near = rows['flags'][0, :5].unbind(-1)
    # The vine: the first word, then the unary's node over the binary's.
    # Prefix: word, non, part, word, word.
    assert is_operator.tolist() == [0., 1., 1., 0., 0.]
    assert (taken * 2).tolist() == [0., 1., 2., 0., 0.] and (had * 2).tolist() == [0., 1., 2., 0., 0.]
    assert not still_open.any()
    assert first.tolist() == [0., 0., 1., 1., 0.] and second.tolist() == [0., 0., 0., 0., 1.]
    assert on_vine.tolist() == [1., 1., 0., 0., 0.] and near.tolist() == [.5, 1., 0., 0., 0.]
    symbols, takes, gives = seat_tables(language)
    non, part = speech.operations.index('non'), speech.operations.index('part')
    # An operator's node takes its operator's arguments and is what it gives.
    assert torch.equal(rows['takes'][0, 1], takes[non]) and torch.equal(rows['takes'][0, 2], takes[part])
    assert torch.equal(rows['is'][0, 1], gives[non]) and torch.equal(rows['is'][0, 2], gives[part])
    # A leaf takes nothing and is on each seat as its value fits it.
    nodes = order[0, :5]
    for at in (0, 3, 4):
        assert not rows['takes'][0, at].any()
        torch.testing.assert_close(rows['is'][0, at], speech.value_scores(tree[C.BUFFER][0, nodes[at]]))
    assert not rows['is'][0, 5:].any() and not rows['flags'][0, 5:].any()


def test_an_operator_with_an_argument_open_is_read_as_pending(built):
    """The item 1.3 grammar applies an operator and then its arguments in
    turn: a binary operator's node with one argument is read with one open."""
    language = built.languageSpace
    tree = list(grown(language, rows=1))
    order = C.prefix(tuple(tree))
    part = int(order[0, 2])
    children = tree[C.CHILDREN].clone()
    removed = int(children[0, part, 1])
    children[0, part, 1] = -1
    tree[C.CHILDREN] = children
    rows = node_rows(language, tuple(tree))
    at = C.prefix(tuple(tree))[0].tolist().index(part)
    _, taken, had, still_open, *_ = rows['flags'][0, at].tolist()
    assert (taken * 2, had * 2, still_open * 2) == (2., 1., 1.)
    assert removed not in C.prefix(tuple(tree))[0].tolist()


def test_at_its_start_the_read_changes_no_score(built):
    language = built.languageSpace
    layer = language.language_layer.operation_layer
    chooser = layer.chooser
    assert chooser.seat_match.shape == (len(language.parts_of_speech.arguments),) * 2
    assert torch.equal(chooser.seat_match, torch.eye(len(chooser.seat_match)))
    assert chooser.prefix_projection.shape == (chooser.hidden, len(chooser.seat_match) + FLAGS)
    assert not chooser.prefix_projection.any() and not chooser.flag_weight.any()
    tree, other = grown(language), grown(language, rules=False)
    attention = built.attention_network
    h = torch.randn(2, attention.width)
    with torch.no_grad():
        without = attention.scores(h)
        with_read = attention.scores(h, tree)
        if not chooser.use_sigma_pi:
            assert torch.equal(without, with_read)
            return
        # What the read gives the head is nothing, whatever stands in the tree.
        rows = node_rows(language, tree)
        assert not chooser.read_prefix(rows, layer._menu_seats).any()
        # A live Sigma/Pi head reads nothing as its two independent literal
        # lanes' difference (e81babb6e4), which is one value and not exactly
        # zero: every rule's score takes that one value, the same for every
        # tree, and no rule's score moves against another's.
        added = chooser.score_prefix(rows, layer._menu_seats)
        assert torch.equal(added, added[:1, :1].expand_as(added))
        assert torch.equal(with_read, without + added.to(without))
        assert torch.equal(with_read, attention.scores(h, other))


def test_once_taught_a_rules_score_reads_what_stands_in_the_tree(built):
    language = built.languageSpace
    layer = language.language_layer.operation_layer
    chooser = layer.chooser
    names = language.rule_names
    kept = {name: value.clone() for name, value in chooser.state_dict().items()}
    try:
        with torch.no_grad():
            torch.manual_seed(0)
            chooser.prefix_projection.normal_(0., 1.)
        if chooser.use_sigma_pi:
            # The read reaches the menu through the chooser's head, whose
            # Sigma/Pi last stage starts at zero (the dense head starts
            # drawn): a taught chooser has a taught head too.
            from chooser_fixtures import randomize_head
            randomize_head(chooser.sp_head)
        # The same words: once with a binary rule and a unary rule taken,
        # once with none. (An untaught model has no word on any seat, so two
        # trees that differ in their words alone are read alike.)
        first, second = grown(language), grown(language, rules=False)
        # The same hidden state of Attention for both.
        attention = built.attention_network
        h = torch.randn(2, attention.width)
        scores = [attention.scores(h, tree) for tree in (first, second)]
        part = names.index('part')
        change = float((scores[0][:, part] - scores[1][:, part]).abs().max())
        print('part score, the tree with its rules and without: differs by', change)
        assert change > 0
        # Operators that take different seats read the same tree
        # differently once a node is on a seat one of them takes: here the
        # last word is put on part's first argument by hand (an untaught
        # model has no word on a seat).
        rows = node_rows(language, first)
        reads = chooser.read_prefix(rows, layer._menu_seats)
        assert reads.shape == (2, len(names), chooser.hidden)
        non = names.index('non')
        assert torch.equal(reads[:, part], reads[:, non])
        seat = language.parts_of_speech.index['part_argin1']
        rows['is'][:, 4, seat] = 1.
        reads = chooser.read_prefix(rows, layer._menu_seats)
        assert not torch.equal(reads[:, part], reads[:, non])
        # The score's gradient reaches the read's weights.
        scores[0][:, part].sum().backward()
        for name in ('prefix_projection', 'seat_match', 'flag_weight'):
            grad = getattr(chooser, name).grad
            assert grad is not None and float(grad.abs().sum()) > 0, name
    finally:
        chooser.load_state_dict(kept)
        chooser.zero_grad()


def test_the_loops_round_gives_the_chooser_the_tree(built, monkeypatch):
    """A round of the loop of looks reads the tree in prefix order."""
    from test_item18_expect import read
    seen = []
    rows = TreeRead.node_rows

    def recorded(language, tree):
        out = rows(language, tree)
        seen.append(int(out['valid'].sum()))
        return out
    monkeypatch.setattr(TreeRead, 'node_rows', recorded)
    with torch.no_grad():
        read(built, 'alpha gamma')
    built.End()
    print('nodes read at each round', seen)
    assert seen


def test_clause_reads_modified_verb_then_object_then_subject(clause_built):
    # The conditioning order is the retired clause rules' own behaviour;
    # this test declares them.
    language = clause_built.languageSpace
    ops = language.language_layer.operation_layer
    layers = {r.method_name: a.gl for r, a in zip(language._compose_binary_rules, ops.ops)}
    tree = C.empty(1, 8, ops.d_model, nodes=32)
    stores = language.operator_stores
    # Stored child roles: change(subject, verb(modifier(verb, manner), object)).
    for token in ('subject', 'verb_leaf', 'manner', 'modifier', 'object', 'verb', 'change'):
        if token in ('modifier', 'verb', 'change'):
            stores.open(tree)
            try:
                with torch.no_grad():
                    assert layers[token]().all()
            finally:
                tree = stores.close()
        else:
            tree, _ = C.deposit(tree, torch.rand(1, ops.d_model), torch.ones(1, dtype=torch.bool), order=0)
    surface = C.prefix(tree)
    clause, subject, vp, modified, verb, manner, obj = surface[0, :7].tolist()
    order = TreeRead.application_prefix(language, tree)
    assert order[0, :7].tolist() == [clause, vp, modified, manner, verb, obj, subject]
    assert (order[0, 7:] == -1).all()
    rows = node_rows(language, tree)
    # Presentation changes while the subject remains the clause's first formal input.
    assert rows['flags'][0, 1, 5] == 1 and rows['flags'][0, 6, 4] == 1
    assert torch.equal(C.prefix(tree), surface)

    # The loop can expose pending nodes. Removing the preferred child must
    # still visit the remaining child; removing the other one must do likewise.
    for missing, remaining in ((1, verb), (0, manner)):
        pending = list(tree)
        children = tree[C.CHILDREN].clone()
        children[:, modified, missing] = -1
        pending[C.CHILDREN] = children
        visits = TreeRead.application_prefix(language, tuple(pending))[0]
        assert visits[visits >= 0].tolist() == [clause, vp, modified, remaining, obj, subject]
