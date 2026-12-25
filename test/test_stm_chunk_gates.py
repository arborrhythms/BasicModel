"""Step 3's field, lifetime and recall certificates, with explicit vectors."""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from Memory import STMChunks as chunks
from PrependedSymbols import SymbolEntries, stage, reconcile
from Meaning import ConceptualMeaning
from QueryWork import QueryWorkBudget


def test_prepend_preserves_content_without_a_separate_meaning_chart():
    from Memory import MediumTermMemory
    from PrependedSymbols import symbolize
    pool = MediumTermMemory(2,n_vectors=90)
    key = ('ltm','fixture',1)
    value = torch.arange(1,17,dtype=torch.float32)/17
    from memory_fixtures import attach, put
    owner,store = attach(pool,16,'fixture')
    key = ('ltm',store.address_domain,1)
    put(store,key,value)
    pool.open(key,kind=None,when=1,value=value,pending=False)
    owner.similarity_codebook.mereology = SimpleNamespace(
        meaning_pairs=0,percept_width=8,percept_event_width=16)
    actual = symbolize(owner,store,key,pool.entries[key])
    torch.testing.assert_close(actual,value,rtol=0,atol=0)
    assert actual.data_ptr() != value.data_ptr()


@pytest.mark.parametrize('order',(1,2))
def test_bind_menu_at_each_order_and_kept_mention_commit(monkeypatch,order):
    from test_clause_acceptance import SentenceFixture
    from chunk_fixtures import prepend, record
    from ReferenceContext import prepare_operands
    from ClauseJournal import finish_clause
    f = SentenceFixture(monkeypatch)
    w = f.cs.nDim  # the fixture's concept width (_D)
    keys = []
    for i in (0,1):
        from dataclasses import replace
        from test_reference_close import known_concept
        concept = known_concept(f.cs, torch.eye(w)[i], order=order)
        meaning = replace(ConceptualMeaning.from_description(torch.eye(w)[i]),
            bindings={'_identity': ('sym', concept)})
        row = f.store.append_meaning(meaning)
        key = f.store.occurrence_of(row)
        f.cs.mtm.open(key,kind=None,when=i,value=f.store.slots[row],pending=False)
        f.cs.mtm.record_link(key,key,0,kind='reference',order=order)
        keys.append(key)
    state = prepend(f,(),1)
    # §50: both eligible identities are parts of the mention's meaning.
    mention = (torch.eye(w)[0]+torch.eye(w)[1]).reshape(1,1,w)
    state,_ = chunks.deposit(state,mention[:,0],torch.tensor([True]),order=order)
    age = state[chunks.READ].clone()
    bind = next(rule for rule in f.binary if rule.method_name == 'bind')
    menu = prepare_operands(mention.expand(1,2,w),torch.full((1,2),-1),torch.zeros(1,2,dtype=torch.long),
        torch.tensor([[0,0]]),orders=torch.full((1,2),order),rules=(bind,),unary_rules=(),
        active=torch.tensor([[True,False]]),chunk_state=state,bank=None,live=None)
    valid = menu['binary_valid']
    assert int(valid.sum()) == 3
    ids = menu['binary_refs'][...,1][valid].tolist()
    assert set(ids) == {0,*(f.cs.mtm.entries[key].transient for key in keys)}
    torch.testing.assert_close(age,state[chunks.READ],rtol=0,atol=0)
    entry,_,_ = record(f,('bind','subject'),leaf_orders=[order])
    selected = int(entry.identity_actions[-1,4])-1
    chosen = ('ltm',f.store.address_domain,int(entry.identity_origins[selected,1]))
    clause = finish_clause(f.language,entry,registry=f.registry)
    resolver = f.cs.components.reference_close
    plan = resolver.preview(clause,chunks.empty(1,8,w))
    prepared = resolver.prepare(clause,plan)
    written = {}
    row = f.store.write_clause(prepared,written_rows=written,)
    before = f.cs.mtm.entries[chosen].count
    resolver.commit(plan,row,written,document='mention',position=0,training=False)
    assert len(plan['items']) == 1
    item = plan['items'][0]
    occurrence = written.get(('occurrence',id(item['written_node'])))
    assert occurrence is not None and f.cs.mtm.token_of(occurrence) == chosen
    assert f.cs.mtm.entries[chosen].count == before+1
    assert item['written_node'].order == order


def test_content_cue_is_pushed_at_the_end_of_the_vine_with_stored_stamp_and_identities():
    from test_layout_removal import pending_chain
    from Memory import ShortTermMemory
    from Queries import ThoughtLTMCapability
    store,rows,_,_,_,chain = pending_chain()
    owner = store._concept_owner()
    owner.stm = ShortTermMemory(batch=1,capacity=8,concept_dim=store.nDim)
    from clock_fixtures import for_stm
    clock = for_stm(owner.stm)
    for key in tuple(owner.mtm.entries):owner.mtm.forget(key)
    for number in range(1,8):
        state,_ = chunks.deposit(owner.stm.state,torch.full((1,store.nDim),number/10),torch.tensor([True]))
        owner.stm.set_state(state)
    old = owner.stm.state[chunks.READ].clone()
    reader = ThoughtLTMCapability(store=lambda:store,equal=lambda *_:0.,tau_id=.9)
    stored_time = store.entry_time(chain).clone()
    result = store.cued_rows(store.meaning_of(chain), references=(chain,),
        max_records=1, work=QueryWorkBudget(64))
    assert not store.push_recalled(result['value'][0], work=QueryWorkBudget(64))
    assert result['value'] and not result['incomplete']
    state = owner.stm.state
    when = clock.when_encoding.encode(clock.present())
    torch.testing.assert_close(store.entry_time(chain),stored_time,rtol=0,atol=0)
    assert state[chunks.REFS][0,7,0].tolist() == [chunks.RELATION,chain[1]]
    torch.testing.assert_close(state[chunks.WHEN][0,7],when,rtol=0,atol=0)
    torch.testing.assert_close(state[0][0,7,store.when_start:store.when_start+4],when,rtol=0,atol=0)
    assert state[chunks.READ][0,7] > old.max()
    assert int(chunks.at(state)[0]) == 7
    assert all(owner.mtm.token_of(store.occurrence_of(row)) is not None for row in rows)
    # The tree now holds eight nodes; the next arrival is dropped.
    state,index = chunks.deposit(state,torch.full((1,store.nDim),.9),torch.tensor([True]))
    assert index.tolist() == [-1]


def test_expired_and_promoted_transient_ids_cannot_alias_resident_chunks():
    from Memory import MediumTermMemory
    pool = MediumTermMemory(2,n_vectors=90)
    store = SimpleNamespace(address_domain='fixture')
    first,second = ('ltm','fixture',1),('ltm','fixture',2)
    pool.open(first,kind=None,when=1,value=torch.ones(4),pending=False)
    state,_ = chunks.deposit(chunks.empty(1,8,4),torch.ones(1,4),torch.tensor([True]),identity=90,
        refs=torch.tensor([[[chunks.IDENTITY_REF,90],[chunks.OCCURRENCE,1]]]))
    pool.forget(first)
    pool.open(second,kind=None,when=2,value=torch.full((4,),.2),pending=False)
    assert pool.entries[second].transient == 90
    clean = reconcile(state,pool,store)
    assert clean[chunks.IDENTITY][0,0] == -1
    assert chunks.bind_menu(clean,torch.ones(1,1,4))[-1].sum() == 1
    state,_ = chunks.deposit(clean,torch.full((1,4),.2),torch.tensor([True]),identity=90,
        refs=torch.tensor([[[chunks.IDENTITY_REF,90],[chunks.OCCURRENCE,2]]]))
    pool.promote(second,7)
    promoted = reconcile(state,pool,store)
    selected = promoted[chunks.IDENTITY] == 7
    assert selected.sum() == 1
    assert promoted[chunks.REFS][selected][0,0].tolist() == [chunks.SYMBOL,7]


def test_unpublished_timeline_cannot_survive_as_a_recent_identity(monkeypatch):
    from test_clause_acceptance import SentenceFixture
    f = SentenceFixture(monkeypatch)
    row = f.store.append_meaning(ConceptualMeaning.from_description(torch.eye(f.store.nDim)[0]))
    key = f.store.occurrence_of(row)
    f.cs.mtm.open(key,kind=None,when=1,value=f.store.slots[row],pending=False)
    f.cs.mtm.record_link(key,key,0,kind='reference',order=1)
    identity = f.cs.mtm.entries[key].transient
    state = chunks.empty(1,8,8)
    refs = torch.tensor([[[chunks.IDENTITY_REF,identity],[chunks.OCCURRENCE,key[-1]]]])
    for named in (True,False):
        state,_ = chunks.deposit(state,torch.ones(1,8),torch.tensor([True]),
            identity=identity,timeline=1,refs=refs,named=named)
    result = f.cs.components.reference_close.committed_chunks(state,dict(items=()),{},stream=0)
    # Every node of the tree keeps its question and loses the trial identity.
    assert result[chunks.IDENTITY].eq(-1).all()
    assert result[chunks.TIMELINE].eq(0).all()
    assert result[1].item() == 2 and result[0][0,:2].eq(1).all()


def test_prepend_transients_do_not_prime_or_place_and_promoted_symbol_registers(monkeypatch):
    from test_placement_surface import lesson
    from ClauseRow import attach_clause_index
    from Memory import Ideas
    from Models import BasicModel
    import weakref
    cs,derived,rows,reading = lesson(monkeypatch)
    store = Ideas(cs.similarity_codebook.W.shape[-1],capacity=32,percept_width=derived.percept_width, relation_capacity=8192, address_domain='stm-v1', working=True)
    object.__setattr__(cs,'_clause_store_ref',weakref.ref(store))
    attach_clause_index(SimpleNamespace(),store,cs)
    entries = SymbolEntries(1,2,8,store.nDim)
    for name in ('concept_ids','object_ids'):
        entries.stage_words(name,torch.tensor([[cs.concept_id_at_row(rows[0])]]))
    for name in ('concept_rows','object_rows','lookup_rows'):
        entries.stage_words(name,torch.tensor([[rows[0]]]))
    entries.stage_words('lookup_atoms',cs.similarity_codebook.W[rows[:1]][None])
    entries.stage_words('lookup_sentence_ids',torch.zeros(1,1,dtype=torch.long))
    isp = SimpleNamespace(symbol_entries=entries,_sentence_present_mask=torch.ones(1,dtype=torch.bool),
                          data=SimpleNamespace(inputLength=32))
    class Model:
        _prime_sentence_symbols = BasicModel._prime_sentence_symbols
        word_surface_capacity = 64
        reconstruction_basis_limit = 2
        _open_sentence_slot = 0
        inputSpace = isp
        perceptualSpace = None
        from types import SimpleNamespace as Namespace
        attention = Namespace(control=SimpleNamespace(_compose_binary_rules=()))
        wholeSpace = propertySpace = None
        symbolSpace = SimpleNamespace(ltm_store=store)
        def _concept_owner(self):return cs
    model = Model()
    from clock_fixtures import install
    install(model)
    row = store.append_meaning(ConceptualMeaning.from_description(cs.similarity_codebook.W[rows[0]].detach()))
    key = store.occurrence_of(row)
    cs.mtm.open(key,kind=None,when=1,value=store.slots[row],pending=False)
    cs.mtm.record_link(key,key,0,kind='reference',order=1)
    state = stage(model,chunks.empty(1,8,store.nDim),torch.tensor([True]))
    identity = cs.mtm.entries[key].transient
    assert cs._concept_row_of(identity) is None
    assert entries.concept_ids[0,0] == identity and entries.concept_rows[0,0] == -1
    witnesses = derived.placement_witnesses.clone()
    isp._ar_concept_lookup_rows = entries.read('lookup_rows')
    isp._ar_concept_lookup_sentence_ids = entries.read('lookup_sentence_ids')
    model._prime_sentence_symbols(0)
    torch.testing.assert_close(derived.placement_witnesses,witnesses,rtol=0,atol=0)
    assert torch.all(cs._sentence_seen_rows[cs._sentence_seen_rows >= 0] != identity)
    symbol = cs.concept_id_at_row(rows[1])
    cs.mtm.promote(key,symbol)
    state = stage(model,state,torch.tensor([True]))
    assert entries.concept_ids[0,0] == symbol and entries.concept_rows[0,0] == rows[1]
    model._prime_sentence_symbols(0)
    assert rows[1] in cs._sentence_seen_rows[0].tolist()
    before = int(derived.placement_witnesses[rows[1]])
    derived.observe_close(reading)
    assert int(derived.placement_witnesses[rows[1]]) == before+1


def test_retired_modules_and_transient_checkpoint_version():
    from Memory import MediumTermMemory
    for name in ('MTMOverlay','TimelineOverlay'):
        with pytest.raises(ModuleNotFoundError):__import__(name)
    root = Path(__file__).resolve().parents[1]/'bin'
    assert not any(('import MTMOverlay' in file.read_text() or 'import TimelineOverlay' in file.read_text())
                   for file in root.glob('*.py'))
    pool = MediumTermMemory(2,n_vectors=90)
    state = pool.state()
    state.pop('transient_ids')
    with pytest.raises(ValueError,match='transient'):
        pool.restore(state)


def test_staging_fills_the_symbol_entries_and_leaves_the_tree(monkeypatch):
    from test_clause_acceptance import SentenceFixture
    f = SentenceFixture(monkeypatch)
    w = f.cs.nDim  # the fixture's concept width (_D)
    row = f.store.append_meaning(ConceptualMeaning.from_description(torch.eye(w)[0]))
    key = f.store.occurrence_of(row)
    f.cs.mtm.open(key,kind=None,when=1,value=f.store.slots[row],pending=False)
    f.cs.mtm.record_link(key,key,0,kind='reference',order=1)
    entries = SymbolEntries(1,1,8,w)
    model = SimpleNamespace(_concept_owner=lambda:f.cs,inputSpace=SimpleNamespace(symbol_entries=entries),
        symbolSpace=SimpleNamespace(ltm_store=f.store),_open_sentence_slot=0)
    from clock_fixtures import install
    install(model)
    empty = chunks.empty(1,8,w)
    state = stage(model,empty,torch.tensor([True]))
    identity = f.cs.mtm.entries[key].transient
    assert int(entries.concept_ids[0,0]) == identity
    torch.testing.assert_close(entries.lookup_atoms[0,0],f.store.slots[row].to(entries.lookup_atoms),rtol=0,atol=0)
    # STM holds the tree alone: staging places nothing in it and reads nothing.
    for before,after in zip(empty,state):
        torch.testing.assert_close(after,before,rtol=0,atol=0)
    for i in range(1,8):
        state,_ = chunks.deposit(state,torch.full((1,w),i/10),torch.tensor([True]))
    previous = tuple(value.clone() for value in state)
    state = stage(model,state,torch.tensor([True]))
    for before,after in zip(previous,state):
        torch.testing.assert_close(after,before,rtol=0,atol=0)
    state,arrived = chunks.deposit(state,torch.ones(1,w),torch.tensor([True]))
    assert arrived.tolist() == [7]


@pytest.mark.parametrize('admission_order', ((0, 1, 2, 3), (3, 2, 1, 0)))
def test_prepend_breaks_equal_time_ties_by_admission_and_keeps_event_recency(monkeypatch, admission_order):
    from test_clause_acceptance import SentenceFixture
    fixture = SentenceFixture(monkeypatch)
    w = fixture.cs.nDim  # the fixture's concept width (_D)
    rows = [fixture.store.append_meaning(ConceptualMeaning.from_description(torch.eye(w)[i])) for i in range(4)]
    pool = fixture.cs.mtm
    admitted = []
    for index in admission_order:
        row = rows[index]
        key = fixture.store.occurrence_of(row)
        pool.open(key, kind=None, when=7, value=fixture.store.slots[row], pending=False)
        pool.record_link(key,key,0,kind='reference',order=1)
        admitted.append(key)
    entries = SymbolEntries(1, 1, 8, w)
    pointers = {name: value.data_ptr() for name, value in entries.named_buffers()}
    model = SimpleNamespace(_concept_owner=lambda: fixture.cs,
        inputSpace=SimpleNamespace(symbol_entries=entries),
        symbolSpace=SimpleNamespace(ltm_store=fixture.store), _open_sentence_slot=0)
    from clock_fixtures import install
    install(model)
    state = stage(model, chunks.empty(1, 8, w), torch.tensor([True]))
    expected = [pool.entries[key].transient for key in admitted]
    assert entries.concept_ids[0, :4].tolist() == expected
    # The field stays in the symbol entries, and the bind menu offers it first.
    from PrependedSymbols import discourse
    assert not bool(chunks.held(state).any())
    mention = torch.ones(1, 1, w)
    assert chunks.bind_menu(state, mention, discourse=discourse(model.inputSpace, mention))[1][0, 0, 1:5].tolist() == expected

    # A later event still outranks the tie; its older peers keep admission order.
    pool.event(admitted[-1], admitted[-1], verb=1, role=0, when=8)
    stage(model, chunks.empty(1, 8, w), torch.tensor([True]))
    assert entries.concept_ids[0, :4].tolist() == [expected[-1], *expected[:-1]]
    assert pointers == {name: value.data_ptr() for name, value in entries.named_buffers()}
