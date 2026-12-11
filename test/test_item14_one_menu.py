"""One menu, scored by one chooser (item 1.4, sections 3.1 and 3.2).

Each test of the needs is one row of the table of 3.2: an operator is on a
round's menu where what it reads exists, a comparison on the row's STM tree
and its words left. The menu's scores come from the one chooser, every
operator reading the same state of the tree; the generate walk's choices
are rows of that chooser.
"""
from types import SimpleNamespace

import pytest
import torch

import Language
from Language import (NEED_BINARY_NODE, NEED_END, NEED_NOTHING, NEED_PAIR, NEED_TREE, NEED_WORD, NEEDS,
                      operator_needs)
from Memory import STMChunks as C

WIDTH = 4


def tree(words, rules=()):
    """A one-row tree of ``words`` pushes and then ``rules`` (1 binary, 2 unary)."""
    state = C.empty(1, 8, WIDTH)
    for word in range(words):
        state, _ = C.deposit(state, torch.full((1, WIDTH), word + 1.), torch.tensor([True]), order=0)
    for kind in rules:
        choice = SimpleNamespace(applied=torch.tensor([True]), kind=torch.tensor([kind]),
            position=torch.tensor([0]), candidate=torch.ones(1, WIDTH), order=None, head_role=None,
            stack_arity=torch.tensor([2]), identity=None, chunk=None)
        state = C.apply_choice(state, choice)
    return state


def need(kind, state, words_left=0):
    kinds = torch.zeros(1, NEEDS, dtype=torch.bool)
    kinds[0, kind] = True
    return bool(operator_needs(kinds, state, torch.tensor([words_left]))[0, 0])


def test_a_binary_rule_needs_two_nodes_on_the_vine():
    assert not need(NEED_PAIR, tree(0))
    assert not need(NEED_PAIR, tree(1))
    assert need(NEED_PAIR, tree(2))
    assert not need(NEED_PAIR, tree(2, (1,)))


def test_a_unary_rule_and_interpret_need_one_node_on_the_vine():
    assert not need(NEED_END, tree(0))
    assert need(NEED_END, tree(1))
    assert need(NEED_END, tree(2, (1,)))


def test_swap_needs_a_node_a_binary_rule_made():
    assert not need(NEED_BINARY_NODE, tree(2))
    assert not need(NEED_BINARY_NODE, tree(1, (2,)))
    assert need(NEED_BINARY_NODE, tree(2, (1,)))
    # A unary root hides its binary child from a root swap.
    assert not need(NEED_BINARY_NODE, tree(2, (1, 2)))


def test_attend_needs_a_word_left_in_the_input():
    assert need(NEED_WORD, tree(0), words_left=1)
    assert not need(NEED_WORD, tree(3), words_left=0)


def test_a_thought_operator_needs_the_nodes_it_reads():
    # One for a unary operator and query (its key), two for a binary one:
    # the needs of the end of the vine and of its last two entries.
    assert need(NEED_END, tree(1)) and not need(NEED_PAIR, tree(1))
    assert need(NEED_PAIR, tree(2))


def test_generate_output_name_and_next_need_a_node_in_the_tree():
    assert not need(NEED_TREE, tree(0))
    assert need(NEED_TREE, tree(1))
    # A recalled frame or a look's concepts count as nodes, word or not.
    assert need(NEED_TREE, tree(2, (1,)))


def test_done_needs_nothing():
    assert need(NEED_NOTHING, tree(0))
    assert need(NEED_NOTHING, tree(3, (1,)))


def test_a_unary_rule_is_not_taken_straight_after_its_own_inverse():
    kinds = torch.zeros(2, NEEDS, dtype=torch.bool)
    kinds[:, NEED_END] = True
    excluded = torch.tensor([[False, True]])
    allowed = operator_needs(kinds, tree(1), torch.tensor([0]), excluded=excluded)
    assert allowed.tolist() == [[True, False]]


@pytest.fixture(scope='module')
def built(tmp_path_factory):
    from _pytest.monkeypatch import MonkeyPatch
    from test_item17_places import model_for
    patch = MonkeyPatch()
    model = model_for(tmp_path_factory.mktemp('menu'), patch)
    yield model
    model.End()
    patch.undo()


def test_the_language_space_gives_each_operator_its_need(built):
    language = built.languageSpace
    names = language.rule_names
    kinds = language._operator_needs

    def kind(name):
        return {int(k) for k in kinds[names.index(name)].nonzero().flatten()}
    assert kind('attend') == {NEED_WORD}
    assert kind('done') == {NEED_NOTHING}
    assert kind('apply') == {NEED_END}
    assert kind('nothing') == {NEED_NOTHING}
    assert kind('everything') == {NEED_NOTHING}
    binary = [rule.method_name for rule in language._compose_binary_rules]
    unary = [rule.method_name for rule in language._compose_unary_rules]
    ops = language.language_layer.operation_layer
    plain = [name for i, name in enumerate(binary) if not ops.pair_rewrites[i] and not ops.bind_rules[i]]
    assert plain and all(NEED_PAIR in kind(name) for name in plain)
    assert unary and all(NEED_END in kind(name) for name in unary)
    generate = (*language._generate_binary_names, *language._generate_unary_names)
    assert generate and all(NEED_TREE in kind(name) for name in generate)
    for operation in Language.TheGrammar.thought_operations:
        expected = NEED_PAIR if len(operation.operand_roles) >= 2 else NEED_END
        assert expected in kind(operation.semantic_id)
    # The flags in rule_available still take an operator off every menu.
    state = tree(1)
    with torch.no_grad():
        saved = language.rule_available.clone()
        language.rule_available.zero_()
        assert not language.needs(state, torch.tensor([1])).any()
        language.rule_available.copy_(saved)


def test_one_chooser_scores_every_operator_reading_the_same_tree(built):
    language = built.languageSpace
    ops = language.language_layer.operation_layer
    width = ops.d_model
    state = C.empty(1, 8, width)
    for word in range(2):
        state, _ = C.deposit(state, torch.randn(1, width), torch.tensor([True]), order=0)
    menu = language.menu(state, torch.tensor([1]))
    assert menu['scores'].shape == (1, len(language.rule_names))
    assert torch.isfinite(menu['scores']).all()
    assert menu['needs'][0, language.rule_names.index('attend')]
    assert menu['needs'][0, language.rule_names.index('apply')]
    assert torch.equal(torch.isfinite(menu['logits']), menu['needs'])
    # What every operator reads is the tree's read: the same read, the same
    # scores; another tree, other scores.
    read = ops.tree_read(state)
    torch.testing.assert_close(ops.menu_scores(read), menu['scores'], rtol=0, atol=0)
    other = C.soft_reset_rows(state, torch.tensor([True]))
    other, _ = C.deposit(other, torch.randn(1, width) * 4, torch.tensor([True]), order=0)
    assert not torch.equal(language.menu(other, torch.tensor([1]))['scores'], menu['scores'])
    # The scores train the one chooser.
    ops.zero_grad(set_to_none=True)
    ops.menu_scores(read).sum().backward()
    chooser = ops.chooser
    assert chooser.mlp[0].weight.grad is not None and chooser.mlp[0].weight.grad.abs().sum() > 0
    own = [i for i, row in enumerate(ops._menu_rows.tolist()) if row >= len(chooser.tool_embedding)]
    assert own and chooser.menu_embedding.grad is not None


def test_the_generate_walks_choices_are_rows_of_the_one_chooser(built):
    language = built.languageSpace
    ops = language.language_layer.operation_layer
    assert not hasattr(Language, 'GeneratePolicy')
    assert not hasattr(language, 'generate_policy')
    choices = language._generate_choices
    assert choices == len(ops._generate_rows) and choices > 1
    chooser = ops.chooser
    params = {id(p) for p in chooser.parameters()}
    assert all(id(p) in params for p in language.generate_parameters())
    top = torch.randn(3, language._generate_policy_width)
    features = torch.randn(3, choices, Language.GENERATE_FEATURES)
    ops.zero_grad(set_to_none=True)
    logits = language.generate_policy_logits(top, features)
    assert logits.shape == (3, choices)
    logits.sum().backward()
    assert chooser.generate_embedding.grad is not None and chooser.generate_embedding.grad.abs().sum() > 0
    assert chooser.mlp[0].weight.grad is not None


def test_rules_act_at_the_end_of_the_vine_and_swap_needs_a_binary_node(monkeypatch):
    from Language import OperationSelectionLayer

    class Add(torch.nn.Module):
        def forward(self, left, right):
            return left + right

    class Swap(torch.nn.Module):
        preserves_pair = True

        def forward(self, left, right):
            return right

    class Negate(torch.nn.Module):
        def forward(self, value):
            return -value
    grammar = Language.Grammar()
    grammar.configure({'Symbolic': {'compose': {'rule': ['F = sum(F, F)', 'F = swap(F, F)', 'F = not(F)']}}})
    monkeypatch.setattr(Language, 'TheGrammar', grammar)
    layer = OperationSelectionLayer(d_model=2, ops=[Add(), Swap()], unary_ops=[Negate()])
    x = torch.tensor([[[1., 2.], [3., 4.]]])
    depth = torch.tensor([2])
    for ready, swap_legal in ((None, False), (torch.tensor([True]), True)):
        _, _, route = layer(x, depth=depth, swap_ready=ready)
        logits = route['logits'][0]
        nb = layer.r_reduce
        assert torch.isfinite(logits[0])                      # the binary rule on the last two
        assert bool(torch.isfinite(logits[1])) == swap_legal  # swap on a node a binary rule made
        unary = logits[nb:nb + 2]
        assert not torch.isfinite(unary[0]) and torch.isfinite(unary[1])  # the unary at the end only


def test_thought_operators_are_not_limited_at_an_open_slot():
    from Meaning import ConceptualMeaning
    from ThoughtReferences import with_slots
    from ThoughtStream import candidates
    meaning = ConceptualMeaning.from_description(torch.ones(WIDTH))
    root = with_slots(meaning, (('referent', 0),))
    offered = [SimpleNamespace(semantic_id=name, open_roles=(), request=meaning)
               for name in ('part', 'implies', 'recall')]
    registry = SimpleNamespace(controller_candidates=lambda *args, **kwargs: list(offered),
                               executable_operation_ids=())
    result = candidates(registry, root, meaning, meaning, (), stm=None)
    assert [item.semantic_id for item in result] == ['part', 'implies', 'recall']


def test_lit_symbols_reads_the_codebook_by_the_lit_symbols_indices():
    from RequestRead import lit_symbols
    W = torch.arange(24.).reshape(6, 4)
    reads = []

    def lookup_rows(rows, streams=False):
        reads.append(rows.clone())
        return W[rows]
    owner = SimpleNamespace(similarity_codebook=SimpleNamespace(W=W, lookup_rows=lookup_rows))
    field = torch.zeros(1, 6, 2)
    field[0, 4] = torch.tensor([.5, 0.])
    field[0, 1] = torch.tensor([0., .25])
    codes, lanes = lit_symbols(owner, field)
    # Only the indices the codebook is read at; every unlit symbol reads zero.
    assert len(reads) == 1 and reads[0].numel() == codes.shape[1]
    lit = lanes.abs().sum(-1) > 0
    assert int(lit.sum()) == 2
    torch.testing.assert_close(codes[lit], torch.stack((W[4], W[1])))
    torch.testing.assert_close(lanes[lit], torch.tensor([[.5, 0.], [0., .25]]))
    assert not codes[~lit].any()


def test_every_operator_reads_the_tree_and_the_activations_over_symbols(built):
    language = built.languageSpace
    ops = language.language_layer.operation_layer
    width = ops.d_model
    state = C.empty(1, 8, width)
    state, _ = C.deposit(state, torch.randn(1, width), torch.tensor([True]), order=0)
    # The projection is the layer's own initialiser, not a stated value.
    assert ops.symbol_projection.weight.abs().sum() > 0
    codes = torch.randn(1, 3, width)
    lanes = torch.tensor([[[1., 0.], [0., 1.], [0., 0.]]])
    plain = ops.tree_read(state)
    read = ops.tree_read(state, (codes, lanes))
    assert not torch.equal(read, plain)
    # A symbol not lit adds nothing.
    torch.testing.assert_close(ops.tree_read(state, (codes[:, :2], lanes[:, :2])), read)
    scores = language.menu(state, torch.tensor([1]), symbols=(codes, lanes))['scores']
    torch.testing.assert_close(ops.menu_scores(read), scores, rtol=0, atol=0)
    assert not torch.equal(scores, language.menu(state, torch.tensor([1]))['scores'])
    # The scores train the projection; the field and the tree are read detached.
    codes.requires_grad_(True)
    ops.zero_grad(set_to_none=True)
    ops.menu_scores(ops.tree_read(state, (codes, lanes))).sum().backward()
    assert ops.symbol_projection.weight.grad is not None and ops.symbol_projection.weight.grad.abs().sum() > 0
    assert codes.grad is None


def test_a_round_that_took_its_rule_leaves_the_choice_that_rule_alone(monkeypatch):
    """The loop's round takes a rule from the one menu; the compose choice
    that applies it is given that rule alone (``only_rule``): every other
    rule and stopping are off it, in the rows that named a rule; a row that
    named none chooses as before; a rule that cannot be taken leaves the row
    to stop."""
    from Language import OperationSelectionLayer

    class Add(torch.nn.Module):
        def forward(self, left, right):
            return left + right

    class Times(torch.nn.Module):
        def forward(self, left, right):
            return left * right

    class Negate(torch.nn.Module):
        def forward(self, value):
            return -value
    grammar = Language.Grammar()
    grammar.configure({'Symbolic': {'compose': {'rule': ['F = sum(F, F)', 'F = product(F, F)', 'F = not(F)']}}})
    monkeypatch.setattr(Language, 'TheGrammar', grammar)
    layer = OperationSelectionLayer(d_model=2, ops=[Add(), Times()], unary_ops=[Negate()])
    x = torch.tensor([[[1., 2.], [3., 4.]]]).expand(4, -1, -1)
    # Rows: the second binary rule, the unary rule, none named, and a binary
    # rule where one entry stands.
    depth = torch.tensor([2, 2, 2, 1])
    kind = torch.tensor([1, 2, 0, 1])
    local = torch.tensor([1, 0, 0, 0])
    _, path, free = layer(x, depth=depth)
    _, path, route = layer(x, depth=depth, only_rule=(kind, local))
    logits, open_ = route['logits'], torch.isfinite(route['logits'])
    nb = layer.r_reduce
    # Row 0: the second binary rule alone.
    assert open_[0].tolist() == [False, True, False, False, False]
    assert int(route['kind'][0]) == 1 and int(route['op'][0]) == 1
    # Row 1: the unary rule at the end of the vine alone.
    assert open_[1].nonzero().flatten().tolist() == [nb + 1]
    assert int(route['kind'][1]) == 2 and int(route['op'][1]) == 0
    # Row 2 named no rule: its choice is what it was.
    assert torch.equal(logits[2], free['logits'][2])
    # Row 3: a binary rule needs two entries; nothing of it can be taken,
    # and the row stops.
    assert open_[3].tolist() == [False, False, False, False, True]
    assert int(route['kind'][3]) == 0
