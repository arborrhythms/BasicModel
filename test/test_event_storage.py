"""A kept event keeps its result, field and source authority through closing."""
from dataclasses import replace
import pytest
import torch
from ClauseJournal import finish_clause
from Extension import ConceptSet, Node
from reading_fixtures import record_reading
from test_clause_acceptance import SentenceFixture


@pytest.mark.parametrize('relation', ('part',))
def test_event_uses_its_kept_result_after_a_verb_projects_the_relation(monkeypatch, relation):
    from chunk_fixtures import declare_compose
    f = SentenceFixture(monkeypatch)
    # A verb phrase headed by an ended relation keeps that relation's event:
    # the retired verb rule's own projection, declared here.
    declare_compose(f, 'verb')
    reading = record_reading(f.language, f.program(('verb', (relation, 'member', 'kind'), 'action')))
    events = torch.zeros(len(reading.actions), 6, dtype=torch.long)
    events[2] = events.new_tensor((0, 1, 0, -1, 0, 1))
    reading = replace(reading, identity_actions=events,
        identity_origins=torch.tensor([[1, f.noun('member'), 0]]),
        identity_ids=torch.tensor([f.noun('member')]), identity_values=reading.leaves[:1],
        identity_leaves=torch.zeros(len(reading.leaves), dtype=torch.long))
    clause = finish_clause(f.language, reading, registry=f.registry)
    assert clause.identity['action'] == 2
    result = clause.identity['result']
    from IdentityRows import carrier
    assert not torch.equal(carrier(f.cs, result), carrier(f.cs, clause.composition.point))
    written = {}
    f.store.write_clause(clause, trust=.7, written_rows=written)
    event = written.get('root_event_occurrence') or written['root_occurrence']
    actual = f.store.slots[f.store.location(event)].clone()
    if f.store.when_start is not None:
        actual[f.store.when_start:f.store.when_start+4] = result[f.store.when_start:f.store.when_start+4]
    torch.testing.assert_close(carrier(f.cs, actual), carrier(f.cs, result), rtol=0, atol=0)
    torch.testing.assert_close(clause.identity['result_composition'].point, result, rtol=0, atol=0)


@pytest.mark.parametrize('trust', (0., .4))
def test_embedded_event_takes_its_sentences_authority(monkeypatch, trust):
    f = SentenceFixture(monkeypatch)
    child = f.clause(('part', 'member', 'kind'))
    child = replace(child, evidence=(.8, .25), identity=dict(
        event=(0, 1, 0, -1, 0, True), result=child.composition.children[1].point))
    root = replace(f.clause(('disjunction', 'first', 'second')), companions=(child,))
    written = {}
    f.store.write_clause(root, trust=trust, written_rows=written)
    event = written['event_occurrence', id(child)]
    group = written['occurrence_groups'][event]
    assert f.store.location(event) is not None
    assert [float(f.store.trust[f.store.location(row)]) for row in group] == pytest.approx(
        [.8*trust, -.25*trust] if trust else [0.])


def test_event_close_carries_its_own_operated_field(monkeypatch):
    f = SentenceFixture(monkeypatch)
    clause = f.clause(('part', 'member', 'kind'))
    point = clause.composition.children[1].point
    field = Node(ConceptSet(torch.tensor([f.noun('kind')]), torch.tensor([[.6, .2]])))
    result = replace(clause.composition.children[1], extension=(field,))
    clause = replace(clause, identity=dict(event=(0, 1, 0, -1, 0, True),
        result=point, result_composition=result))
    meanings = []
    append = f.store.append_meaning
    def capture(meaning, **kwargs):
        meanings.append(meaning)
        return append(meaning, **kwargs)
    monkeypatch.setattr(f.store, 'append_meaning', capture)
    f.store.write_clause(clause, trust=.7)
    assert meanings[-1].extension == (field,)


def test_action_outcome_lands_in_durable_store_and_survives_mtm_restore(monkeypatch):
    from Memory import MediumTermMemory
    f = SentenceFixture(monkeypatch)
    pool = f.cs.mtm
    clause = f.clause(('part', 'member', 'kind'))
    value = clause.composition.children[1].point
    clause = replace(clause, identity=dict(event=(0, 1, 0, -1, 0, True), result=value))
    written = {}
    relation = f.store.write_clause(clause, trust=.7, written_rows=written)
    address = written['root_event_occurrence']
    assert isinstance(relation, tuple) and f.store.location(address) is not None
    subject = f.store.append_idea(value)
    subject = f.store.occurrence_of(subject)
    pool.open(subject, kind=None, when=0, value=value)
    pool.event(subject, address, verb=1, role=0, when=1, before=value)
    pool.close(f.store, stream=0, references=(subject,))
    saved = pool.state()
    recovered = MediumTermMemory(pool.capacity, horizon=pool.horizon,
                                 n_vectors=int(pool.transient_ids[0]), field_width=pool.field_width,
                                 concept_dim=pool.bind_links.width)
    recovered._owner = pool._owner
    f.cs.mtm = recovered
    recovered.restore(saved)
    event, = recovered.entries[subject].events
    torch.testing.assert_close(recovered.event_value(event), value)
    row = f.store.location(address)
    assert row is not None
    assert f.store.row(row)['trust'] == pytest.approx(.7 * clause.evidence[0])
    for _ in range(recovered.horizon + 1):
        recovered.close(f.store, stream=0)
    assert f.store.location(address) is not None
    assert f.store.location(relation) == relation


def test_consolidated_working_idea_moves_to_ltm_with_its_time():
    from Memory import Ideas, LongTermMemory
    from RowTime import encoder
    from architecture import WHERE_WIRES, WHEN_WIRES
    width = WHERE_WIRES + WHEN_WIRES
    durable = LongTermMemory(width, capacity=3)
    durable._model_present = lambda: 9
    working = Ideas(width, capacity=3, address_domain='stm-v1', working=True)
    point = torch.linspace(0, 1, width)
    point[-WHEN_WIRES:] = encoder().encode(9)
    working_row = working.append_idea(point, evidence=(.8, 0.), surprise=1.)
    name = working.row_name(working_row)
    durable._model_present = lambda: 10
    row = durable.consolidate_idea(working, name, (.8, 0.), None, None, 1.)
    assert torch.equal(durable.slots[row][:width - WHEN_WIRES], point[:width - WHEN_WIRES])
    assert torch.equal(durable.slots[row][-4:], encoder().encode(9))
    assert float(durable.trust[row]) == pytest.approx(.8)
    # No order is stored with an idea: both stores derive it from what the row names.
    assert durable.order_of_row(row) == working.order_of_row(working_row)
    later = durable.append_idea(1 - point)
    assert durable.occurrence_of(later)[-1] > durable.occurrence_of(row)[-1]
