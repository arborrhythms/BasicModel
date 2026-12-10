"""Cover-segment recurrence, pool lifetime and retained identity promotion."""
from order_fixtures import force_order
from chunk_fixtures import context as chunk_context
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from ClauseRow import Clause, Composition
from Meaning import ConceptualMeaning
from MemoryConsolidation import consolidate
from Memory import MediumTermMemory
from ReferenceContext import SituationFrame
from test_reference_close import fixture
from test_medium_term_memory import mention, snapshot, unchanged


@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_promotion_threshold_compares_at_the_configured_precision(dtype):
    import math
    from MemoryConsolidation import eligible_activity
    tiny = torch.finfo(dtype).tiny
    values = torch.tensor([0., tiny / 2, tiny, .25, .7, .9, 1.], dtype=dtype)
    for value in values.tolist():
        for threshold in (value, math.nextafter(value, 1.), math.nextafter(value, 0.)):
            for written in (False, True):
                expected = [x >= threshold and (written or x != 1.) for x in values.tolist()]
                assert eligible_activity(values, threshold, written).tolist() == expected
    compiled = torch.compile(eligible_activity, backend='eager', fullgraph=True)
    assert compiled(values, .9, True).tolist() == [x >= .9 for x in values.tolist()]


def kept(resolver, clause, frames=(), *, document='consolidation', position=0, stream=0):
    plan = resolver.preview(clause, chunk_context(resolver, frames), stream=stream)
    prepared = resolver.prepare(clause, plan)
    written = {}
    row = resolver.store.write_clause(prepared,
          written_rows=written)
    resolver.commit(plan, row, written, document=document, position=position, training=False)
    return row, plan


def native(owner, point):
    symbol = owner.new_concept()
    force_order(owner, symbol, 0)
    with torch.no_grad():
        owner.similarity_codebook.W[owner._csw_concept_row(0, symbol)].copy_(point)
    return symbol






def test_token_promotes_at_three_sentences_with_the_occurrence_fold_and_keeps_its_state():
    resolver, store, atoms = fixture()
    owner, pool = resolver.components.owner, resolver.components.owner.mtm
    kind = native(owner, atoms[0])
    verb = native(owner, atoms[3])
    def actual(node, frames=(), *, position=0):
        root = Clause(ConceptualMeaning.from_description(node.point), point=node.point,
            order=0, evidence=(1., 0.), children=(node,), refs=(('clause', 0), -1, -1),
            factored_refs=(('clause', 0), verb, -1))
        plan = resolver.preview(root, chunk_context(resolver, frames), stream=0)
        prepared = resolver.prepare(root, plan)
        written = {}
        row = store.write_clause(prepared,
                                  written_rows=written)
        resolver.commit(plan, row, written, document='consolidation', position=position, training=False)
        from FamiliarTier import promote_candidates
        promote_candidates(owner)
        return store.location(written[('occurrence', id(plan['items'][0]['written_node']))]), plan
    first, _ = actual(mention(atoms[0], reference=kind))
    token = store.occurrence_of(first)
    frame = SituationFrame.from_row(store.row(first))
    second, _ = actual(mention(atoms[0]+atoms[1], mode='bind'), (frame,), position=1)
    assert pool.entries[token].symbol is None
    # A repeated sentence is a distinct retained observation (§17.21).
    third, _ = actual(mention(atoms[0]+atoms[1], mode='bind'), (frame,), position=1)
    assert pool.entries[token].symbol is not None
    # The lifecycle certificate supplies the fourth kept binding. A newly
    # seeded identity no longer has its descriptive fold as its position;
    # discovering that binding from geometry is a separate contract.
    node = mention(atoms[0]+atoms[1]+atoms[2], mode='bind')
    node = replace(node, reference_request=dict(node.reference_request, compose_bind=1),
        identity=dict(handle=1, origins=torch.tensor([[2, token[-1], 1]])))
    fourth, _ = actual(node, (frame,), position=2)
    entry = pool.entries[token]
    assert entry.occurrences == (token, store.occurrence_of(second), store.occurrence_of(third), store.occurrence_of(fourth))
    assert entry.kind == kind and entry.symbol is not None and entry.count == 4
    expected = atoms[0] + 2*atoms[1]/3
    torch.testing.assert_close(owner.similarity_codebook.trust.content[owner._concept_row_of(entry.symbol)], expected)
    from ConceptPlacement import seed
    torch.testing.assert_close(owner.similarity_codebook.W[owner._concept_row_of(entry.symbol)], seed(entry.symbol, expected))
    assert resolver._derivation_symbol(token) == entry.symbol
    changed = store.append_idea(atoms[3])
    pool.event(token, store.occurrence_of(changed), verb=verb, role=0, when=50,
        before=pool.value_of(token))
    consolidate(owner, store)
    torch.testing.assert_close(pool.value_of(token), atoms[3])
    torch.testing.assert_close(owner.similarity_codebook.trust.content[owner._concept_row_of(entry.symbol)], expected)
    from ConceptPlacement import seed
    torch.testing.assert_close(owner.similarity_codebook.W[owner._concept_row_of(entry.symbol)], seed(entry.symbol, expected))
    restored = MediumTermMemory(pool.capacity,pool.horizon,n_vectors=int(pool.transient_ids[0]), field_width=pool.field_width)
    restored.restore(pool.state())
    assert restored.entries[token].symbol == entry.symbol and restored.names == pool.names
    assert restored.closes == pool.closes and restored.accesses == pool.accesses


def test_many_mentions_in_one_sentence_do_not_promote():
    resolver, store, atoms = fixture()
    owner, pool = resolver.components.owner, resolver.components.owner.mtm
    rows = [store.write_clause(mention(atoms[n]), )
            for n in range(3)]
    token = store.occurrence_of(rows[0])
    pool.open(token, kind=None, value=atoms[0], when=1)
    for row in rows[1:]:
        pool.bind(token, store.occurrence_of(row), kind=None, value=store.slots[row], when=2)
    before = snapshot(resolver)
    consolidate(owner, store)
    assert pool.entries[token].symbol is None
    unchanged(resolver, before)


def test_expiry_counts_kept_closes_per_stream_and_document_end_keeps_rows():
    resolver, store, atoms = fixture()
    owner, pool = resolver.components.owner, resolver.components.owner.mtm
    row, _ = kept(resolver, mention(atoms[0]), document='first', stream=0)
    token = store.occurrence_of(row)
    before = snapshot(resolver)
    for _ in range(20):
        pool.close(store, stream=1)
    assert token in pool.entries
    for _ in range(16):
        pool.close(store, stream=0)
    assert token in pool.entries
    pool.close(store, stream=0)
    assert token not in pool.entries and pool.token_of(token) is None
    unchanged(resolver, before)
    row, _ = kept(resolver, mention(atoms[1]), document='second', position=1)
    token = store.occurrence_of(row)
    for _ in range(16):
        pool.close(store, stream=0)
    pool.close(store, stream=0, references=(token,))
    assert token in pool.entries
    before = snapshot(resolver)
    # The production teardown consumes the cursor's document-end marks.
    from Models import BasicModel
    model = SimpleNamespace(_thought_document_ends=(True,), _sentence_sources=((('second', 1),),),
        _concept_owner=lambda: owner)
    BasicModel._end_step(model)
    assert token in pool.entries and pool.names
    for _ in range(pool.horizon + 1):
        pool.close(store, stream=0)
    assert token not in pool.entries and not pool.names
    unchanged(resolver, before)


@pytest.mark.parametrize('operation', ('open', 'bind'))
def test_reclosing_a_mention_does_not_erase_another_tokens_event(operation):
    resolver, store, atoms = fixture()
    pool = resolver.components.owner.mtm
    first, _ = kept(resolver, mention(atoms[0]), position=0)
    second, _ = kept(resolver, mention(atoms[1]), position=1)
    a, b = store.occurrence_of(first), store.occurrence_of(second)
    pool.event(a, b, verb=1, role=2, when=3)
    events = pool.entries[a].events
    before = snapshot(resolver)
    if operation == 'open':
        pool.open(b, kind=None, when=4, value=atoms[1])
    else:
        pool.bind(a, b, kind=None, when=4, value=atoms[1])
    assert pool.entries[a].events == events
    unchanged(resolver, before)
    pool.forget(b)
    assert not pool.entries[a].events


def test_standalone_order_one_composite_gets_a_site_through_its_head():
    resolver, store, atoms = fixture()
    owner = resolver.components.owner
    word = native(owner, atoms[0])
    tree = Composition(atoms[0], (Composition(atoms[1]),
        Composition(atoms[0], reference=word, word_id=word)), operation='surface', head_role=2, order=1)
    clause = Clause(ConceptualMeaning.from_description(atoms[0]), point=atoms[0], order=1, composition=tree)
    before = snapshot(resolver)
    plan = resolver.preview(clause, chunk_context(resolver, ()))
    assert len(plan['items']) == 1 and plan['items'][0]['own_object']
    torch.testing.assert_close(plan['items'][0]['cue'], atoms[0])
    unchanged(resolver, before)
    row, plan = kept(resolver, clause)
    token = owner.mtm.token_of(store.occurrence_of(row))
    assert token == store.occurrence_of(row)
    torch.testing.assert_close(owner.mtm.value_of(token), atoms[0])


def test_definition_cache_rebuilds_after_forgetting_and_restore():
    from test_definition_rows import model, admit
    from Definitions import DefinitionIndex
    from definition_fixtures import forget_definition
    import copy
    m = model()
    owner = m._concept_owner()
    word, obj = admit(m, 'sample')
    store, index = owner._concept_allocator.layer(0), owner.definitions
    saved = copy.deepcopy(store.orders_state())
    forget_definition(owner, word, obj)
    assert index.objects(word) == () and index.words(obj) == ()
    store.load_orders_state(saved)
    assert index.objects(word) == (obj,) and index.words(obj) == (word,)
    rebuilt = DefinitionIndex(owner._concept_allocator)
    assert rebuilt.objects(word) == (obj,) and rebuilt.description(word) == index.description(word)


def test_event_without_factored_refs_uses_the_captured_verb_reading(monkeypatch):
    from test_clause_acceptance import SentenceFixture
    from test_identity_threading import recorded_identity_reading
    from ClauseJournal import finish_clause
    f = SentenceFixture(monkeypatch)
    from reading_fixtures import application
    entry, _, _ = recorded_identity_reading(f, application('action', ('bind', 'subject')))
    clause = finish_clause(f.language, entry, registry=f.registry)
    verb = native(f.cs, torch.ones(16)*.25)
    from Spaces import _concept_alloc_of
    alloc = _concept_alloc_of(f.cs)
    word = alloc.new_concept()
    alloc.symbol_types[word] = {'word'}
    alloc.symbol_types[verb] = {'concept', 'object'}
    # A word reads its object, and is read by it, through its row.
    from order_fixtures import force_order
    force_order(f.cs, word, 0)
    f.cs._csw_concept_row(0, word)
    # §52 item 109: only the definition writer names this lexical pair.
    assert f.cs.interpret.define(word, verb,
        description=dict(forms=('event-form',), parts=((901,),), wholes=()))
    # A captured record can carry the lexical handle when the factored view
    # is absent.
    identity = dict(clause.identity)
    identity['event'] = tuple(word if index == 3 else value for index, value in enumerate(identity['event']))
    clause = replace(clause, factored_refs=None, identity=identity)
    resolver = f.cs.components.reference_close
    _, plan = kept(resolver, clause)
    events = [event for token in f.cs.mtm.entries.values() for event in token.events]
    assert events and events[-1].verb == verb
    assert resolver._participants()


def test_pending_alias_and_later_self_arrival_leave_the_same_token_pending():
    from test_reference_arrivals import world, named
    resolver, store, atoms, words, _ = world()
    # §50: a lexical site's held meaning is its dictionary's current content.
    owner = resolver.components.owner
    with torch.no_grad():
        owner.similarity_codebook.W[owner._concept_row_of(words['x'])].copy_(atoms[0])
    def site(leaf):
        node = named(atoms[0], words['x'])
        return replace(node, point=atoms[0], meaning=ConceptualMeaning.from_description(atoms[0]),
            composition=replace(node.composition, point=atoms[0], leaves=(leaf,)),
            reference_request=dict(node.reference_request, content=atoms[0], cue=atoms[0], leaves=(leaf,)))
    first, second = site(0), site(1)
    clause = Clause(ConceptualMeaning.from_description(atoms[0]), point=atoms[0],
        children=(first, second), refs=(('clause', 0), -1, ('clause', 1)))
    row, plan = kept(resolver, clause)
    token = plan['items'][0]['reference']
    assert plan['items'][1]['reference'] == token
    assert len(plan['arrivals']) == 1 and plan['arrivals'][0]['reference'] == token
    assert resolver.components.owner.mtm.entries[token].pending
    frame = replace(SituationFrame.from_row(store.row(row)), activations=tuple(
        (use, None, 0) for use in resolver.components.owner.mtm.entries[token].occurrences))
    before = snapshot(resolver)
    clocks = dict(resolver.components.owner.mtm.closes)
    later = resolver.preview(site(2), chunk_context(resolver, (frame,)), stream=0)
    assert later['items'][0]['selected'] == token
    assert len(later['arrivals']) == 1 and later['arrivals'][0]['selected'] == token
    assert resolver.components.owner.mtm.closes == clocks
    unchanged(resolver, before)


@pytest.mark.parametrize('corruption', ('clock', 'access', 'document', 'symbol'))
def test_invalid_expiry_or_promotion_checkpoint_keeps_the_existing_pool(corruption):
    resolver, store, atoms = fixture()
    row, _ = kept(resolver, mention(atoms[0]))
    pool = resolver.components.owner.mtm
    key = store.occurrence_of(row)
    saved, bad = pool.state(), pool.state()
    value = pool.value_of(key).clone()
    if corruption == 'clock':
        bad['closes'] = ((0, -1),)
    elif corruption == 'access':
        bad['accesses'] = ((key, ((0, 99),)),)
    elif corruption == 'document':
        bad['documents'] = ((key, b'bad'),)
    else:
        bad['entries'][0]['symbol'] = 0
    with pytest.raises(ValueError):
        pool.restore(bad)
    assert pool.names == {key: pool.names[key]} and pool.closes == dict(saved['closes'])
    torch.testing.assert_close(pool.value_of(key), value)


def test_kept_closes_with_one_model_tick_do_not_refresh_an_unmentioned_token():
    resolver, store, atoms = fixture()
    store._model_present = lambda: 7
    pool = resolver.components.owner.mtm
    first, _ = kept(resolver, mention(atoms[0]), position=0)
    token = store.occurrence_of(first)
    for position in range(1, 17):
        kept(resolver, mention(atoms[1]), position=position)
    assert token in pool.entries
    kept(resolver, mention(atoms[1]), position=17)
    assert token not in pool.entries
    assert store.location(token) is not None


def test_capacity_eviction_during_close_drops_only_the_evicted_tokens_history(monkeypatch):
    from ClauseJournal import finish_clause
    from test_clause_acceptance import SentenceFixture
    from test_identity_threading import recorded_identity_reading
    f = SentenceFixture(monkeypatch)
    f.cs.mtm = MediumTermMemory(capacity=2,n_vectors=f.cs.nVectors)
    import weakref
    f.cs.mtm._owner = weakref.ref(f.cs)
    from chunk_fixtures import higher_word
    for name in ('subject','alias','place','target'):
        f.noun(name, order=1)
        higher_word(f, name)
    from reading_fixtures import application
    tree = ('add',
        application(application('move', ('lower_unary', ('surface', 'd', 'place'))), ('lower_unary', 'subject')),
        application(application('affect', ('lower_unary', ('surface', 'd', 'target'))), ('lower_unary', 'alias')))
    entry, _, _ = recorded_identity_reading(f, tree, dummy_binds=(0,1,2,3))
    resolver = f.cs.components.reference_close
    clause = finish_clause(f.language, entry, registry=f.registry)
    plan = resolver.preview(clause, chunk_context(resolver, ()))
    prepared = resolver.prepare(clause, plan)
    written = {}
    row = f.store.write_clause(prepared, written_rows=written, )
    before = snapshot(resolver)
    resolver.commit(plan, row, written, document='capacity-close', position=0, training=False)
    names = [written[('occurrence', id(item['written_node']))] for item in plan['items']]
    assert len(names) == 4 and len(f.cs.mtm.entries) == 2
    # Event collections share this capacity: the final participant and the
    # final event occupy the two seats, and every evicted history is gone.
    assert all(f.cs.mtm.token_of(name) is None for name in names[:-1])
    assert f.cs.mtm.token_of(names[-1]) is not None
    assert sum(entry.refinement.get('member_kind') == 'event'
               for entry in f.cs.mtm.entries.values()) == 1
    assert all(store_row is not None for store_row in map(f.store.location, names))
    assert f.cs.mtm.entries[f.cs.mtm.token_of(names[-1])].events
    unchanged(resolver, before)


def test_a_kept_bind_refreshes_its_token_even_when_model_time_is_unchanged():
    resolver, store, atoms = fixture()
    store._model_present = lambda: 7
    pool = resolver.components.owner.mtm
    first, _ = kept(resolver, mention(atoms[0]), position=0)
    token = store.occurrence_of(first)
    frame = SituationFrame.from_row(store.row(first))
    for position in range(1, 16):
        kept(resolver, mention(atoms[1]), position=position)
    # The link must arrive within the horizon; mere retention is insufficient.
    bound, _ = kept(resolver, mention(atoms[0], mode='bind'), (frame,), position=16)
    assert pool.token_of(store.occurrence_of(bound)) == token
    for position in range(17, 33):
        kept(resolver, mention(atoms[1]), position=position)
    assert token in pool.entries
    kept(resolver, mention(atoms[1]), position=33)
    assert token not in pool.entries and store.location(token) is not None


def test_surface_wrapped_relation_does_not_add_a_standalone_object():
    resolver, store, atoms = fixture()
    relation = Composition(atoms[0], (Composition(atoms[1]), Composition(atoms[2])), operation='equal')
    wrapped = Composition(atoms[0], (Composition(atoms[3]), relation), operation='surface', head_role=2, order=1)
    clause = Clause(ConceptualMeaning(atoms[:3], torch.ones(3,dtype=torch.bool)),
        point=None, order=1, relation='part', composition=wrapped)
    before = snapshot(resolver)
    plan = resolver.preview(clause, chunk_context(resolver, ()))
    assert plan['items'] == []
    unchanged(resolver, before)


@pytest.mark.parametrize('retirement', ('capacity', 'expiry'))
def test_retiring_a_token_keeps_another_tokens_event_until_row_reclamation(retirement):
    resolver, store, atoms = fixture()
    pool = resolver.components.owner.mtm = MediumTermMemory(capacity=2)
    import weakref
    pool._owner = weakref.ref(resolver.components.owner)
    arow, _ = kept(resolver, mention(atoms[0]), position=0)
    brow, _ = kept(resolver, mention(atoms[1]), position=1)
    crow = store.write_clause(mention(atoms[2]), )
    a, b, c = map(store.occurrence_of, (arow, brow, crow))
    pool.event(a, b, verb=1, role=2, when=50)
    events = pool.entries[a].events
    before = snapshot(resolver)
    if retirement == 'capacity':
        pool.close(store, stream=0, references=(a,))  # Capacity now uses the shared access clock.
        pool.open(c, kind=None, when=51, value=atoms[2])
    else:
        for _ in range(17):
            pool.close(store, stream=0, references=(a,))
    assert pool.token_of(b) is None
    assert pool.entries[a].events == events
    unchanged(resolver, before)
    pool.forget(b)
    assert not pool.entries[a].events
