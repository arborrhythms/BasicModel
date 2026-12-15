"""Certificate 52 (sigma-pi §21, rule 60): the query on LTM matches the top of
STM's stack and pushes its top row there; and rule 65 as far as the key's
entry: each object fills its own slot."""
from dataclasses import replace

import pytest
import torch
from architecture import WHERE_WIRES, WHEN_WIRES

# Every width of this world is one percept band (.where and .when): 8 -> 16.
_B = WHERE_WIRES + WHEN_WIRES


def world(*, wff=False, episodic=4):
    """A conceptual space with four objects, an STM of one stream and an LTM
    of three rows whose entries are {a, b}, {c, d} and {a, c at one half}."""
    from Memory import ShortTermMemory, LTM0
    from clock_fixtures import for_stm
    from test_cs_sparse_weights import _cs
    from ClauseRow import attach_clause_index
    from EpisodicMemory import write
    from Meaning import ConceptualMeaning
    stm = ShortTermMemory(batch=1, concept_dim=_B)
    model = for_stm(stm)
    owner = _cs(nS=64, order=1, dim=_B)
    objects = [owner.new_concept(order=0) for _ in range(4)]
    owner.stm = stm
    store = LTM0(_B, capacity=16 if wff else 8, percept_width=_B, episodic_concepts=episodic)
    attach_clause_index(model, store, owner)
    a, b, c, d = objects
    rows = []
    if wff:
        return SimpleWorld(owner, stm, store, objects, rows)
    for subject, ids, values in ((a, [a, b], [1., 1.]), (c, [c, d], [1., 1.]), (a, [a, c], [1., .5])):
        meaning = replace(ConceptualMeaning.from_description(torch.ones(_B)), role_refs=(('sym', subject), None, None))
        row = store.append_meaning(meaning, trust=.8)
        write(store, row, (torch.tensor(ids + [-1] * (4 - len(ids))), torch.tensor(values + [0.] * (4 - len(values)))))
        rows.append(row)
    return SimpleWorld(owner, stm, store, objects, rows)


class SimpleWorld:
    def __init__(self, owner, stm, store, objects, rows):
        self.owner, self.stm, self.store, self.objects, self.rows = owner, stm, store, objects, rows

    def reader(self):
        from Queries import ThoughtLTMCapability
        return ThoughtLTMCapability(store=lambda: self.store, equal=lambda *_: 0., tau_id=.25, row=0)

    def idea(self, ids, *, question=False):
        """A thought's idea whose extension is ``ids`` at one, on top of the stack."""
        from Extension import ConceptSet, Node
        from Meaning import ConceptualMeaning
        from ThoughtChunks import put
        from ThoughtReferences import with_slots
        meaning = replace(ConceptualMeaning.from_description(torch.ones(_B)),
                          role_refs=(('sym', ids[0]), None, None),
                          extension=(Node(ConceptSet(torch.tensor(ids), torch.tensor([[1., 0.]] * len(ids)))),))
        if question:
            meaning = with_slots(meaning, (('referent', 2),), pair=(0., 0.))
        return put(self.stm, meaning, row=0)

    def recall(self, pattern):
        from QueryWork import QueryWorkBudget
        return self.reader().recall(pattern, max_records=8, work=QueryWorkBudget(256))

    def top(self):
        """The row the top chunk of the stack points at, or None."""
        from Memory import STMChunks as chunks
        state = self.stm.state
        index = int(chunks.at(state)[0])
        if index < 0:
            return None
        kind, name = state[chunks.REFS][0, index, 0].tolist()
        if kind != chunks.OCCURRENCE:
            return 'thought'
        return self.store.location(('ltm', self.store.address_domain, int(name)))

    def depth(self):
        from Memory import STMChunks as chunks
        return int(self.stm.state[chunks.DEPTH][0])


def test_52a_a_question_on_top_pushes_the_row_that_answers_it_and_one_row_only():
    w = world()
    a, b, *_ = w.objects
    question = w.idea([a, b], question=True)
    before = w.depth()
    found = w.recall(question)
    assert found['pushed'] and len(found['frames']) == 1
    assert w.depth() == before + 1
    assert w.top() == w.rows[0]


def test_52b_an_idea_that_is_no_question_pushes_the_row_most_like_it():
    w = world()
    _, _, c, d = w.objects
    idea = w.idea([c, d])
    found = w.recall(idea)
    assert found['pushed']
    assert w.top() == w.rows[1]


def test_52c_a_second_query_does_not_push_the_row_the_first_pushed():
    w = world()
    a, b, *_ = w.objects
    question = w.idea([a, b], question=True)
    w.recall(question)
    assert w.top() == w.rows[0]
    depth = w.depth()
    # The key is now the row just pushed; it is held on the stack and left
    # out, and the row most like it is pushed above it.
    found = w.recall(question)
    pushed = [w.store.location(frame['occurrence']) for frame in found['frames']]
    assert w.rows[0] not in pushed
    assert w.top() != w.rows[0] and w.depth() == depth + (1 if found['pushed'] else 0)
    assert w.top() == w.rows[2]


def test_52d_nothing_on_the_stack_or_a_top_with_no_entry_pushes_nothing():
    from Understanding import ConceptualField
    w = world()
    field = ConceptualField(torch.tensor(w.objects[:2]), torch.tensor([[1., 0.], [1., 0.]])[:, None, None],
                            torch.zeros(1, 1, 2), torch.zeros(1, 1, 2), None)
    assert w.top() is None
    found = w.recall(field)
    assert not found['pushed'] and not found['frames'] and w.top() is None
    # A thought on top whose idea has no extension, and no grammar to give
    # one: no entry, so no key.
    from Meaning import ConceptualMeaning
    from ThoughtChunks import put
    put(w.stm, ConceptualMeaning.from_description(torch.ones(_B)), row=0)
    depth = w.depth()
    found = w.recall(field)
    assert not found['pushed'] and not found['frames']
    assert w.depth() == depth and w.top() == 'thought'


def test_65_each_object_in_the_key_fills_its_own_slot():
    """No object is kept as a word's: with no blank objects, an object a
    word names fills its own slot, as every object does."""
    from EpisodicMemory import stm_key
    w = world()
    a, b, c, d = w.objects
    w.idea([a, b])
    key, = stm_key(w.store, w.stm, 0)
    ids = set(key.field.ids.tolist())
    assert {a, b} <= ids and d not in ids


@pytest.mark.parametrize('episodic', [0, 4])
@pytest.mark.parametrize('agree', [True, False])
def test_ordinary_recall_reads_both_wff_clauses_and_keeps_their_evidence(agree, episodic):
    from test_item11_state_and_wff import _clause_of, _stm_tree
    from Memory import STMChunks
    from Meaning import ConceptualMeaning

    w = world(wff=True, episodic=episodic)
    alec, bea, object_, verb = torch.eye(_B)[:4]
    # Join in STM. LTM writes one tree and never manufactures a conjunction.
    other = alec if agree else bea
    joint = torch.eye(_B)[4]
    clause = _clause_of(_stm_tree(
        [alec, object_, verb, other, object_, verb, joint],
        [(-1, -1), (-1, -1), (0, 1), (-1, -1), (-1, -1), (3, 4), (2, 5)],
        vine=[6]))
    from OrderContract import rule_id
    # Each leaf is a seated concept: two subjects and the one object.
    subject, rival, object_id, _ = w.objects
    leaves = {0: subject, 1: object_id, 3: subject if agree else rival, 4: object_id}
    for slot, concept in leaves.items():
        clause['rows'][slot], = w.owner.concept_rows_for_ids((concept,))
    # Two judgments and their conjunction, each naming its rule.
    for slot, name in ((2, 'part'), (5, 'part'), (6, 'conjunction')):
        clause['rule'][slot], clause['operator'][slot] = rule_id(name), 17
    clause['truth'][2, 0] = .75
    clause['truth'][5, 0] = .25
    head, = w.store.write_wff([clause])['roots']
    roots = w.store.operands_of(head)
    assert len(set(roots)) == 2
    references = [w.store.occurrence_of(row) for row in roots]
    assert all(w.owner.mtm.token_of(ref) is None for ref in references)
    state, _ = STMChunks.deposit(w.stm.state, verb[None], torch.tensor([True]))
    w.stm.set_state(state)
    read = {}
    for _ in roots:
        result = w.recall(ConceptualMeaning.from_description(verb))
        assert result['pushed'] and result['value'] is None
        row = w.top()
        assert row in roots and row in w.store.operands_of(head)
        assert w.owner.mtm.token_of(w.store.occurrence_of(row)) is not None
        subject, _ = w.store.operands_of(row)
        read[row] = (subject, tuple(result['frames'][0]['evidence']))
    assert set(read) == set(roots)
    assert (read[roots[0]][0] == read[roots[1]][0]) == agree
    assert [read[row][1] for row in roots] == [(.75, 0.), (.25, 0.)]


def test_ask_does_not_cache_a_reference_in_mtm():
    from types import SimpleNamespace
    from QueryWork import QueryWorkBudget
    from ThoughtFaces import ask
    w = world()
    idea = w.idea(w.objects[:2])
    context = SimpleNamespace(ltm=w.reader(), operand_references=(), operand_values=(),
                              max_records=8, work=QueryWorkBudget(256), continuation=None)
    result = ask(context, {'argin1': idea})
    assert result['pushed']
    assert w.owner.mtm.token_of(result['frames'][0]['occurrence']) is None
