"""``interpret(symbolize(X))`` (Alec, 2026-12-06): "if we have a
word-concept, and we want to find its object-concept ... call symbolize (to
find the containing symbol) then call interpret (to find the right concept,
which is the *other* one than the one we were coming from)". The book's
symbolization goes from a concept to its symbol and its interpretation from
a symbol to a concept (doc/background/theWholePart.epub, 3.7.5 and 3.7.6).

``symbolize`` is a unary above a word the tree holds; ``interpret`` is a
unary above a ``symbolize`` and above nothing else. The same two take a word
to its object and an object to its word: there is no ``name``."""
import pytest
import torch

from Memory import STMChunks as C


def _concept(language, name):
    local = [rule.method_name for rule in language._compose_unary_rules].index(name)
    one = torch.zeros(1, dtype=torch.long)
    concept = int(language.operator_concept(one + 2, one + local)[0])
    assert concept >= 0
    return concept


def _read(tmp_path, monkeypatch, operators):
    from SentenceAttends import Attends
    from reading_fixtures import take_named_rules
    from taught_cut import install, taught_cut
    from test_item18_expect import lesson, read
    model = install(lesson(tmp_path, monkeypatch, operators), taught_cut())
    # Interpretation is a round's choice here, not forced at admission.
    model._concept_owner().interpret.mandatory = False
    # Each word is known before the sentence is read.
    from test_item17_places import nominate
    nominate(model, ('alpha', 'gamma', 'beta', 'alpha gamma beta'))
    take_named_rules(model, monkeypatch, [name for name in ('symbolize', 'interpret') if name in operators.split()])
    trees, end = [], Attends.end

    def ended(self):
        trees.append(self._stack())
        return end(self)
    monkeypatch.setattr(Attends, 'end', ended)
    with torch.no_grad():
        read(model, 'alpha gamma beta')
    return model, trees[-1]


def _nodes(tree, concept):
    return (C.held(tree)[0] & (tree[C.OPERATOR][0] == concept)).nonzero().flatten().tolist()


def test_interpret_sits_above_symbolize_and_symbolize_above_a_word(tmp_path, monkeypatch):
    model, tree = _read(tmp_path, monkeypatch, 'look enqueue symbolize interpret')
    try:
        language = model.attention.control
        symbolize, interpret = _concept(language, 'symbolize'), _concept(language, 'interpret')
        above = _nodes(tree, interpret)
        # One above each unit the reading put in the tree: the three words, and
        # under the pump the spaces between them.
        leaves = (C.held(tree)[0] & (tree[C.CHILDREN][0, :, 0] < 0)).sum()
        assert len(above) == len(_nodes(tree, symbolize)) == int(leaves) >= 3
        for node in above:
            child, other = tree[C.CHILDREN][0, node].tolist()
            assert other < 0 and int(tree[C.OPERATOR][0, child]) == symbolize
            leaf, other = tree[C.CHILDREN][0, child].tolist()
            assert other < 0 and leaf >= 0
            assert int(tree[C.CHILDREN][0, leaf, 0]) < 0, 'symbolize is above a word'
    finally:
        model.End()


def test_interpret_is_not_offered_where_no_symbolize_is_under_it(tmp_path, monkeypatch):
    model, tree = _read(tmp_path, monkeypatch, 'look enqueue interpret')
    try:
        assert not _nodes(tree, _concept(model.attention.control, 'interpret'))
    finally:
        model.End()


def test_the_same_two_take_a_word_to_its_object_and_an_object_to_its_word(tmp_path, monkeypatch):
    from taught_cut import install, taught_cut
    from test_item18_expect import lesson
    model = install(lesson(tmp_path, monkeypatch, 'look enqueue symbolize interpret'), taught_cut())
    try:
        from test_item17_places import nominate
        nominate(model, ('alpha', 'gamma', 'beta', 'alpha gamma beta'))
        owner = model._concept_owner()
        layer, index = owner.interpret, owner.definitions
        # One of the words read is given an object: the two read each other.
        named = next(iter(layer.objectless()))
        from order_fixtures import force_order
        obj = owner.new_concept()
        force_order(owner, obj, 2)
        assert layer.define(named, obj)
        pairs = [(word, index.objects(word)) for word in index.word_ids]
        pairs = [(word, objects[0]) for word, objects in pairs
                 if len(objects) == 1 and index.words(objects[0]) == (word,)]
        assert [word for word, _ in pairs] == [named]
        for word, obj in pairs:
            symbol = layer.symbolize(word)
            assert symbol.source == word and set(symbol.concepts) == {word, obj}
            assert layer.interpret(symbol) == obj
            assert layer.interpret(layer.symbolize(obj)) == word
        # A word with no object: its symbol holds it alone, and read, it
        # stands for itself.
        for word in layer.objectless():
            assert layer.symbolize(word).concepts == (word,)
            assert layer.interpret(layer.symbolize(word)) == word
    finally:
        model.End()


def test_there_is_no_name_operator(tmp_path, monkeypatch):
    from taught_cut import install, taught_cut
    from test_item18_expect import lesson
    model = install(lesson(tmp_path, monkeypatch, 'look enqueue symbolize interpret'), taught_cut())
    try:
        language = model.attention.control
        assert 'name' not in language.rule_names and 'name' not in language.generate_operators
        assert {'symbolize', 'interpret'} <= set(language._generate_unary_names)
    finally:
        model.End()
