"""What an operator may write (item 1.4; Alec, 2026-12-04).

"It may be better to remove all arguments from the signature, and enforce the
contract that they touch only certain datastructures by a unit test." The
declared set of each operator is one table beside ``operator_needs``
(``Language.STORES``, ``LanguageSpace.writes``). Each operator here is run on
a small state with every store of the model snapshotted before and after: the
STM tree, the conceptual activation, the concept store, LTM, the discourse
and the percept store. Only what the operator declares may change.

Run here: every compose rule of the grammar, its kernel (the candidate it
computes) and its application to a row's tree. Checked against their own
declaration, not yet run one by one: the thought operators (their executors'
``write_scope``), ``look``, ``next``, ``done`` and the generate rules; they
are run by this test when the loop applies them (hand-off items 4 to 7).
"""
import hashlib
from types import SimpleNamespace

import pytest
import torch

import Language
from Language import (STORES, STORE_ACTIVATION, STORE_CONCEPTS, STORE_DISCOURSE, STORE_LTM, STORE_PERCEPTS,
                      STORE_STM)
from Memory import STMChunks as C


@pytest.fixture(scope='module')
def built(tmp_path_factory):
    from _pytest.monkeypatch import MonkeyPatch
    from test_item17_places import model_for
    patch = MonkeyPatch()
    model = model_for(tmp_path_factory.mktemp('writes'), patch)
    yield model
    model.End()
    patch.undo()


def _digest(value):
    value = value.detach()
    data = value.cpu().contiguous().flatten().view(torch.uint8).numpy().tobytes() if value.numel() else b''
    return tuple(value.shape), str(value.dtype), hashlib.md5(data).hexdigest()


def _tensors(owner, *, parameters, others):
    """The tensors an owner holds: its parameters, and its buffers and plain
    tensor attributes (tuples and lists of tensors among them)."""
    found = {}
    if parameters and hasattr(owner, 'named_parameters'):
        found.update({'parameter ' + name: value for name, value in owner.named_parameters()})
    if others:
        if hasattr(owner, 'named_buffers'):
            found.update({'buffer ' + name: value for name, value in owner.named_buffers() if value is not None})
        for name, value in vars(owner).items():
            if torch.is_tensor(value):
                found['attribute ' + name] = value
            elif isinstance(value, (list, tuple)) and value and all(torch.is_tensor(item) for item in value):
                found.update({f'attribute {name}[{i}]': item for i, item in enumerate(value)})
    return found


def stores(model):
    """Each store of ``Language.STORES`` as the tensors that hold it."""
    owner = model._concept_owner()
    return {
        STORE_STM: _tensors(model.conceptualSpace.stm, parameters=True, others=True),
        # The field of every percept and concept: what the concept owner
        # holds that is not learned.
        STORE_ACTIVATION: _tensors(owner, parameters=False, others=True),
        # The concepts themselves: the owner's learned rows, and MTM's.
        STORE_CONCEPTS: {**_tensors(owner, parameters=True, others=False),
                         **{'mtm ' + name: value for name, value in
                            _tensors(owner.mtm, parameters=True, others=True).items()}},
        STORE_LTM: _tensors(model.symbolSpace.ltm_store, parameters=True, others=True),
        STORE_DISCOURSE: _tensors(model.inputSpace.symbol_entries, parameters=True, others=True),
        STORE_PERCEPTS: _tensors(owner.basic_percepts, parameters=True, others=True),
    }


def snapshot(model):
    return {store: {name: _digest(value) for name, value in held.items()} for store, held in stores(model).items()}


def written(before, after):
    """The stores that differ between two snapshots, each with what differs."""
    return {store: sorted(name for name in set(before[store]) | set(after[store])
                          if before[store].get(name) != after[store].get(name))
            for store in before if before[store] != after[store]}


def tree(width, words, rules=()):
    """A one-row tree of ``words`` entries and then ``rules`` (1 binary, 2 unary)."""
    state = C.empty(1, 8, width)
    for word in range(words):
        state, _ = C.deposit(state, torch.full((1, width), word + 1.), torch.tensor([True]), order=0)
    for kind in rules:
        state = C.apply_choice(state, choice(kind, torch.ones(1, width)))
    return state


def choice(kind, candidate, *, arity=2):
    return SimpleNamespace(applied=torch.tensor([True]), kind=torch.tensor([kind]), position=torch.tensor([0]),
        candidate=candidate, order=None, head_role=None, stack_arity=torch.tensor([arity]), identity=None,
        chunk=None)


def same(a, b):
    return all(torch.equal(x, y) for x, y in zip(a, b, strict=True))


def test_every_operator_of_the_menu_declares_what_it_writes(built):
    language = built.languageSpace
    names = language.rule_names
    assert language._operator_writes.shape == (len(names), len(STORES))
    declared = {name: language.writes(name) for name in names}
    print({name: sorted(stores) for name, stores in declared.items()})
    # done writes nothing; nothing/everything darken/illuminate the activation store.
    assert declared['done'] == frozenset()
    assert declared['nothing'] == {STORE_ACTIVATION}
    assert declared['everything'] == {STORE_ACTIVATION}
    assert declared['look'] == {STORE_STM, STORE_ACTIVATION}
    assert declared['dequeue'] == declared['enqueue'] == {STORE_STM, STORE_ACTIVATION}
    rules = [rule.method_name for group in (language._compose_binary_rules, language._compose_unary_rules)
             for rule in group]
    thoughts = {operation.semantic_id for operation in Language.TheGrammar.thought_operations}
    for name in rules:
        expected = Language.RULE_WRITES | (Language.thought_writes(name) or frozenset() if name in thoughts
                                           else frozenset())
        assert declared[name] == expected, name
    # A thought operator declares what its executor's write scope names.
    from Queries import THOUGHT_EXECUTORS
    for name in thoughts - set(rules):
        scope = Language.thought_writes(name)
        assert scope is not None and name in THOUGHT_EXECUTORS, name
        assert declared[name] >= scope, name
    # No operator declares the concept store, the discourse or the percept
    # store: concepts are made by MTM and the percepts by the opening, and an
    # identity is registered when a sentence publishes it.
    for name, held in declared.items():
        assert not held & {STORE_CONCEPTS, STORE_DISCOURSE, STORE_PERCEPTS}, name
    # Every operator but done declares something.
    assert [name for name, held in declared.items() if not held] == ['done']


def test_a_compose_rules_kernel_writes_no_store(built):
    """The candidate a rule computes from the end of the vine is a value: no
    store of the model changes while it is computed."""
    language = built.languageSpace
    layer = language.language_layer.operation_layer
    width = layer.d_model
    generator = torch.Generator().manual_seed(1)
    left, right = (torch.rand(1, 1, width, generator=generator) for _ in range(2))
    ran = []
    for rules, operations, binary in ((language._compose_binary_rules, layer.ops, True),
                                      (language._compose_unary_rules, layer.unary_ops, False)):
        assert len(rules) == len(operations)
        for rule, operation in zip(rules, operations):
            before = snapshot(built)
            with torch.no_grad():
                if rule.method_name == 'compound':
                    # Its cases are staged by the owner for a sentence; with
                    # none staged it refuses, and its refusal writes nothing.
                    with pytest.raises(ValueError, match='owner-staged native cases'):
                        operation(left, right)
                else:
                    value = operation(left, right) if binary else operation(left)
                    assert torch.is_tensor(value) and torch.isfinite(value).all(), rule.method_name
            changed = written(before, snapshot(built))
            assert not changed, (rule.method_name, changed)
            ran.append(rule.method_name)
    print('kernels run', ran)
    assert len(ran) == len(set(ran)) == len(language._compose_binary_rules) + len(language._compose_unary_rules)


def test_a_compose_rule_applied_writes_the_tree_it_is_given_and_no_store(built):
    """A rule applied to a row's tree returns the tree it made: the tree it
    was given is not written, and no store of the model changes. What
    changed is the tree, which every rule declares."""
    language = built.languageSpace
    layer = language.language_layer.operation_layer
    width = layer.d_model
    candidate = torch.full((1, width), .5)
    applied = []
    cases = [(rule.method_name, 3 if layer.pair_rewrites[i] else 1, 1 if layer.bind_rules[i] else 2)
             for i, rule in enumerate(language._compose_binary_rules)]
    cases += [(rule.method_name, 2, 1) for rule in language._compose_unary_rules]
    for name, kind, arity in cases:
        # Swap acts on a node a binary rule made; every other rule at the
        # end of a vine of two entries.
        given = tree(width, 2, (1,) if kind == 3 else ())
        kept = tuple(value.clone() for value in given)
        before = snapshot(built)
        made = built.conceptualSpace.apply_language_choice(given, choice(kind, candidate, arity=arity))
        changed = written(before, snapshot(built))
        assert not changed, (name, changed)
        assert same(given, kept), f'{name} wrote the tree it was given'
        assert not same(made, given), f'{name} left the tree as it was'
        assert STORE_STM in language.writes(name), name
        applied.append((name, kind))
    print('applied', applied)
    assert len(applied) == len(cases)


def test_an_operator_with_no_operands_writes_its_node_at_the_end_of_the_vine(built):
    """Called with no operands a rule reads the end of the vine of the stores
    a round opened and writes its node there: the same tree as the rule's
    kernel on the operands handed to it and its choice applied
    (``STMChunks.apply_choice``), which is the path of the compose rounds.
    No store of the model changes; the tree is where it was opened."""
    language = built.languageSpace
    layer = language.language_layer.operation_layer
    stores = language.operator_stores
    width = layer.d_model
    generator = torch.Generator().manual_seed(2)
    written_in_place = []
    cases = [(rule.method_name, adapter, 3 if layer.pair_rewrites[i] else 1, layer.bind_rules[i], i)
             for i, (rule, adapter) in enumerate(zip(language._compose_binary_rules, layer.ops, strict=True))]
    cases += [(rule.method_name, adapter, 2, False, i)
              for i, (rule, adapter) in enumerate(zip(language._compose_unary_rules, layer.unary_ops, strict=True))]
    for name, adapter, kind, bind, place in cases:
        operator = adapter.gl
        assert operator.stores is stores and not stores.is_open
        given = list(tree(width, 2, (1,) if kind == 3 else ()))
        # Two different entries (or the node a rule made) at the end.
        given[C.BUFFER] = torch.rand(given[C.BUFFER].shape, generator=generator)
        given = tuple(given)
        kept = tuple(value.clone() for value in given)
        before = snapshot(built)
        stores.open(given)
        try:
            if bind or name == 'compound':
                # bind's referent and compound's cases come from the round
                # that chose them; neither is written here.
                with pytest.raises((NotImplementedError, ValueError)):
                    operator()
                continue
            with torch.no_grad():
                rows = operator()
        finally:
            made = stores.close()
        assert rows.tolist() == [True], name
        assert not written(before, snapshot(built)), name
        assert same(given, kept), f'{name} wrote the tree it was opened on'
        # The path of the compose rounds: the kernel on the operands, then
        # the choice applied.
        newest, older = (C.gather(given[C.BUFFER], C.at(given, back)[:, None]) for back in (0, 1))
        with torch.no_grad():
            # Swap's value is what stands at the end of the vine: it names
            # the binary node to exchange by content.
            candidate = (newest if kind == 3 else adapter(older, newest) if kind == 1 else adapter(newest))[:, 0]
        head = int(getattr(operator, 'head_role', 0) or 0) or None
        expected = C.apply_choice(given, SimpleNamespace(
            applied=torch.tensor([True]), kind=torch.tensor([kind]), position=torch.tensor([0]),
            candidate=candidate, order=None, head_role=None if head is None else torch.tensor([head]),
            stack_arity=torch.tensor([1 if kind == 2 else 2]), identity=None, chunk=None,
            operator=None if kind == 3 else language.operator_concept(torch.tensor([kind]), torch.tensor([place]))))
        assert same(made, expected), name
        if kind != 3:
            # The node is its operator: it names the operator's concept.
            node = int(C.at(made)[0])
            assert int(made[C.OPERATOR][0, node]) == language.parts_of_speech.seats[
                language.parts_of_speech.operations[int((language._parse_unary_operators if kind == 2
                                                         else language._parse_binary_operators)[place])]].concept
        assert not same(made, given), name
        written_in_place.append(name)
    print('written in place', written_in_place)
    assert len(written_in_place) == len(cases) - 2


def test_an_operator_with_no_operands_writes_nothing_where_what_it_reads_is_absent(built):
    language = built.languageSpace
    layer = language.language_layer.operation_layer
    stores = language.operator_stores
    width = layer.d_model
    binary = next(adapter.gl for rule, adapter in zip(language._compose_binary_rules, layer.ops)
                  if rule.method_name == 'part')
    unary = next(adapter.gl for rule, adapter in zip(language._compose_unary_rules, layer.unary_ops)
                 if rule.method_name == 'non')
    for operator, words in ((binary, 1), (binary, 0), (unary, 0)):
        given = tree(width, words)
        stores.open(given)
        try:
            with torch.no_grad():
                rows = operator()
        finally:
            made = stores.close()
        assert rows.tolist() == [False] and same(made, given)
    # No round has opened the stores: the operator refuses.
    with pytest.raises(RuntimeError, match='no open stores'):
        binary()
