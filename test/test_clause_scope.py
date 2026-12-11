"""The compiled reducer carries clause scope and local references per slot."""
from Memory import Ideas
from types import SimpleNamespace

import torch

from Language import Grammar


def scope(*retired):
    from ClauseScope import ClauseScope
    grammar = Grammar()
    grammar.load_from_grammar_file('complete.grammar')
    binary = [r for r in grammar.rules_upward if r.arity == 2 and r.space_role == 'CS']
    unary = [r for r in grammar.rules_upward if r.arity == 1]
    if retired:
        # S and VP clause forms are the retired clause and verb-phrase
        # rules' own scope behaviour; these tests declare those rules.
        from chunk_fixtures import RETIRED_COMPOSE
        declared = Grammar()
        declared.configure({'Symbolic': {'compose': {'rule': [RETIRED_COMPOSE[name] for name in retired]}}})
        declared._reassign_space_roles_from_layer_classes()
        binary += [r for r in declared.rules_upward if r.method_name in retired]
    return ClauseScope(binary, unary), binary, unary


def choice(rules, name, *, unary=False, position=0):
    return SimpleNamespace(kind=torch.tensor([2 if unary else 1]), position=torch.tensor([position]),
        local_op=torch.tensor([next(i for i, r in enumerate(rules) if r.method_name == name)]),
        applied=torch.tensor([True]), stack_arity=torch.tensor([1 if unary else 2]))


def test_13_relative_clause_pushes_a_scoped_reference_and_taints_its_enclosing_s():
    policy, binary, _ = scope('change', 'verb')
    state = policy.empty(torch.zeros(1, 8, 8))
    for ref in (10, 11, 12, 13):  # he said cats animals
        state = policy.push(state, torch.tensor([True]), torch.tensor([ref]))
    state, ended = policy.apply(state, choice(binary, 'part'), torch.tensor(0))
    assert ended.tolist() == [3]
    assert int(state[0, 0, 1]) == -2  # trial-local reference; no durable ID was minted
    state, ended = policy.apply(state, choice(binary, 'verb'), torch.tensor(1))
    assert ended.tolist() == [0]
    assert policy.slots(state, torch.tensor([2])).tolist() == [1]
    assert int(state[0, 0, 0]) & policy.RELATIVE
    state, ended = policy.apply(state, choice(binary, 'change'), torch.tensor(2))
    assert ended.tolist() == [3] and int(state[0, 0, 1]) == -4


def test_absolute_embedding_pushes_its_point_without_a_reference():
    policy, binary, _ = scope('change', 'verb')
    state = policy.empty(torch.zeros(1, 8, 8))
    for ref in (10, 11, 12, 13):
        state = policy.push(state, torch.tensor([True]), torch.tensor([ref]))
    state, ended = policy.apply(state, choice(binary, 'change'), torch.tensor(0))
    assert ended.tolist() == [1] and int(state[0, 0, 1]) == -1
    state, _ = policy.apply(state, choice(binary, 'verb'), torch.tensor(1))
    state, ended = policy.apply(state, choice(binary, 'change'), torch.tensor(2))
    assert ended.tolist() == [1] and policy.slots(state, torch.tensor([1])).tolist() == [1]


def test_clause_scope_is_fullgraph_and_keeps_other_batch_rows():
    policy, binary, _ = scope()
    state = policy.empty(torch.zeros(1, 8, 8))
    for ref in (1, 2):
        state = policy.push(state, torch.tensor([True]), torch.tensor([ref]))
    op = choice(binary, 'part')
    expected = policy.apply(state, op, torch.tensor(7))
    compiled = torch.compile(policy.apply, backend='eager', fullgraph=True)
    actual = compiled(state, op, torch.tensor(7))
    for left, right in zip(actual, expected):
        torch.testing.assert_close(left, right, rtol=0, atol=0)


def test_committed_close_keeps_recent_chunks_beside_the_output_field():
    from Models import BasicModel
    from test_clause_storage import idea_clause, part_clause
    buffer = torch.randn(2, 8, 4)
    stm = (buffer, torch.ones(2, dtype=torch.long),
           torch.zeros(2, 8, dtype=torch.long), torch.zeros(2, 8, dtype=torch.long),
           torch.full((2, 8), -1, dtype=torch.long), torch.ones(2, 8))
    from chunk_fixtures import from_stack
    from Memory import STMChunks as chunks
    stm = from_stack(*stm)
    lang = [torch.zeros(2)] * 19
    lang[6] = torch.zeros(2, 1, 4)
    lang[10] = torch.zeros(2, 1, 12)
    lang[11] = torch.ones(2, 1, dtype=torch.long)
    lang[17] = torch.zeros(2, 8, 2, dtype=torch.long)
    idea, relation = idea_clause(), part_clause()
    from Memory import LTM0
    store = Ideas(4, capacity=16, relation_capacity=8192, address_domain='stm-v1', working=True)
    from SentenceStrata import SentenceStrata
    owner = SimpleNamespace(symbolSpace=SimpleNamespace(ltm_store=store),
        conceptualSpace=SimpleNamespace(stm=SimpleNamespace(
            strata=SentenceStrata(2, buffer.shape[1], buffer.shape[1], buffer.shape[-1]))))
    from clock_fixtures import install
    install(owner, tick=1)
    owner._sentence_ticks[0] = 1
    state = BasicModel._clause_end_state(owner, (stm, tuple(lang), ()), 0, (idea, relation), (10, 11), ({}, {}))
    # The kept close is the tree's one node, its idea.
    assert state[0][1].tolist() == [1, 1]
    assert state[0][chunks.STACK][:, 0].eq(0).all() and state[0][chunks.STACK][:, 1:].eq(-1).all()
    assert state[0][chunks.READ][:, 0].gt(0).all()
    torch.testing.assert_close(state[0][0][0, 0], idea.point)
    torch.testing.assert_close(state[0][0][1, 0], buffer[1, 0])
    assert not state[0][0][:, 1:].any()
    assert state[0][4].eq(-1).all()
    torch.testing.assert_close(state[1][10][0, 0, :4], idea.point)
    torch.testing.assert_close(state[1][10][1, 0].reshape(3,4), relation.meaning.roles[[2, 0, 1]])
    assert state[1][11].tolist() == [[1], [3]]


def test_nested_relative_operand_does_not_complete_a_three_root_forest():
    policy, binary, _ = scope()
    state = policy.empty(torch.zeros(1, 8, 8))
    for ref in (121, 143, 139, -1):
        state = policy.push(state, torch.tensor([True]), torch.tensor([ref]))
    state, _ = policy.apply(state, choice(binary, 'implies'), torch.tensor(6))
    # The rightmost chunk is a complete implication; the other two roots
    # have no selected predicate between them. They still need composition.
    assert int(state[0, 0, 0]) & policy.RELATIVE
    assert policy.slots(state, torch.tensor([3])).tolist() == [1]
    compiled = torch.compile(policy.slots, backend='eager', fullgraph=True)
    assert compiled(state, torch.tensor([3])).tolist() == [1]


def test_three_root_allowance_reads_the_middle_predicate_not_nested_relations():
    from ClauseRow import predicate_identity
    policy, _, _ = scope()
    state = policy.empty(torch.zeros(2, 8, 8))
    state[:, :3, 1] = torch.tensor([[10, predicate_identity('part'), 11],
                                   [10, 99, 11]])
    state[:, 0, 0] = policy.RELATIVE | policy.SENTENCE | policy.LOCAL
    assert policy.slots(state, torch.tensor([3, 3])).tolist() == [3, 1]
    assert policy.slots(state, torch.tensor([1, 1])).tolist() == [3, 3]
    assert policy.slots(state, torch.tensor([2, 2])).tolist() == [1, 1]


def test_the_close_leaves_the_closed_idea_as_it_found_it():
    """The close stamps nothing (Alec, 2026-12-11): the kept node holds the
    clause's point wire for wire, its time and place bands included, though
    the store, the clock and the top chunk each hold another time."""
    from Models import BasicModel
    from BasicPercepts import WHERE_WIRES
    from Memory import STMChunks as chunks
    from chunk_fixtures import from_stack
    from SentenceStrata import SentenceStrata
    from clock_fixtures import install
    from Meaning import ConceptualMeaning
    from ClauseRow import Clause
    width = WHERE_WIRES + 8
    store = Ideas(width, capacity=16, relation_capacity=64, percept_width=width,
                  address_domain='stm-v1', working=True)
    assert store.when_start is not None
    buffer = torch.randn(1, 4, width)
    stm = from_stack(buffer, torch.ones(1, dtype=torch.long), torch.zeros(1, 4, dtype=torch.long),
                     torch.zeros(1, 4, dtype=torch.long), torch.full((1, 4), -1, dtype=torch.long), torch.ones(1, 4))
    lang = [torch.zeros(1)] * 19
    lang[6], lang[10] = torch.zeros(1, 1, width), torch.zeros(1, 1, 3 * width)
    lang[11], lang[17] = torch.ones(1, 1, dtype=torch.long), torch.zeros(1, 4, 2, dtype=torch.long)
    point = torch.rand(width)
    clause = Clause(ConceptualMeaning(torch.eye(width)[:3], torch.ones(3, dtype=torch.bool)), point=point.clone(),
                    where=torch.rand(WHERE_WIRES), when=torch.rand(4))
    owner = SimpleNamespace(symbolSpace=SimpleNamespace(ltm_store=store),
        conceptualSpace=SimpleNamespace(stm=SimpleNamespace(strata=SentenceStrata(1, 4, 4, width))))
    install(owner, tick=5)
    owner._sentence_ticks[0] = 5
    row = store.append_idea(torch.rand(width), trust=1.)
    for address in (store.occurrence_of(row), -1):
        state = BasicModel._clause_end_state(owner, (stm, tuple(lang), ()), 0, (clause,), (address,), ({},))
        torch.testing.assert_close(state[0][0][0, 0], point, rtol=0, atol=0)
    assert store.location(store.occurrence_of(row)) == row
    torch.testing.assert_close(state[0][0][0, 0], point, rtol=0, atol=0)
    torch.testing.assert_close(state[1][10][0, 0, :width], point, rtol=0, atol=0)
