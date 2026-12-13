"""Fixed shared-working-set mechanisms; vectors and choices are explicit."""
from types import SimpleNamespace

import pytest
import torch

from Memory import STMChunks as chunks
from architecture import AXIS_WIRES, WHERE_WIRES, WHEN_WIRES

#: A percept of four wires of what and the band: its band is [4, PERCEPT).
PERCEPT = 4 + WHERE_WIRES + WHEN_WIRES


def put(state, scalar, *, identity=-1):
    """A node pushed at the end of the vine; one given an identity holds its value."""
    return chunks.deposit(state, state[0].new_full((state[0].shape[0], state[0].shape[-1]), scalar),
        torch.ones(state[0].shape[0], dtype=torch.bool),
        identity=identity, order=1, grammar_order=0, named=identity >= 0)


def test_tree_holds_eight_nodes_and_drops_the_ninth():
    state = chunks.empty(1, 8, 4)
    for value in range(1, 9):
        state, index = put(state, value)
        assert int(index) == value-1
        assert int(state[chunks.STACK][0, index]) == value-1
    state = chunks.read(state, torch.tensor([1]))
    before = tuple(value.clone() for value in state)
    refused, index = put(state, 9)
    assert int(index) == -1
    for actual, expected in zip(refused, before):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_zero_content_is_a_held_node():
    state = chunks.empty(1,8,4)
    state,_ = put(state,0.,identity=80)
    state,second = put(state,.2,identity=81)
    assert int(second) == 1
    for number in range(2,8):
        state,_ = put(state,number/10)
    assert bool(chunks.held(state)[0,0])
    state,index = put(state,.9)
    assert int(index) == -1 and int(state[chunks.IDENTITY][0,0]) == 80


def test_menu_offers_the_discourse_and_kept_bind_takes_its_referent():
    from Spaces import LanguageOperationChoice
    state = chunks.empty(1, 8, 4)
    state, mention = put(state, .4)
    # The identities MTM holds, at the front of the symbol array.
    discourse = (torch.tensor([[[.2]*4, [.6]*4, [0.]*4]]), torch.tensor([[100, 101, -1]]),
                 torch.tensor([[1, 1, -1]]), torch.tensor([[0, 2, 0]]))
    ages = state[chunks.READ].clone()
    values, ids, places, valid = chunks.bind_menu(state, torch.full((1,1,4), .4), discourse=discourse)
    assert valid.sum() == 3
    assert ids[valid].tolist() == [0,100,101]
    assert places[0,0,:4].tolist() == [-1,0,1,2]
    torch.testing.assert_close(ages, state[chunks.READ])
    choice = LanguageOperationChoice(values[:,0,2], torch.ones(1,dtype=torch.long),
        torch.zeros(1,dtype=torch.long), torch.zeros(1,dtype=torch.long),
        torch.ones(1,dtype=torch.bool), torch.ones(1), torch.zeros(1,dtype=torch.long),
        torch.ones(1,dtype=torch.bool), order=torch.ones(1,dtype=torch.long),
        identity=ids[:,0,2], head_role=torch.ones(1,dtype=torch.long),
        stack_arity=torch.ones(1,dtype=torch.long), chunk=torch.full((1,),-1),
        held_bind=torch.tensor([[-1,101,2]]))
    kept = chunks.apply_choice(state, choice)
    # A bind's node takes the mention's place on the vine, the mention under
    # it (the tree is not reduced); STM holds no referent.
    bound = int(chunks.at(kept)[0])
    assert kept[1].item() == 1 and bound != int(mention)
    assert kept[chunks.CHILDREN][0, bound].tolist() == [int(mention), -1]
    assert int(chunks.held(kept).sum()) == 2
    assert kept[chunks.IDENTITY][0,bound] == 101 and kept[chunks.TIMELINE][0,bound] == 2
    torch.testing.assert_close(chunks.stack_view(kept)[0][:,0], torch.full((1,4),.6))


def test_bind_reads_what_mtm_reaches_registered_recent_ltm_and_concepts():
    """The menu offers, through MTM, the identities it holds (the front of
    the symbol array), the rows of recent LTM (the reference bank) and the
    concepts the words resolve to (the bank's types), each by its place."""
    from PrependedSymbols import reachable
    from ReferenceContext import ReferenceBank, ReferenceTypes
    state = chunks.empty(1, 8, 4)
    state, _ = put(state, .4)
    entries = SimpleNamespace(prepend=2, lookup_atoms=torch.tensor([[[.6]*4, [0.]*4]]),
                              concept_ids=torch.tensor([[100, -1]]), concept_orders=torch.tensor([[1, -1]]),
                              timelines=torch.tensor([[2, 0]]))
    source = SimpleNamespace(symbol_entries=entries)
    types = ReferenceTypes(torch.tensor([[7]]), torch.tensor([1]), torch.tensor([[[300]]]),
                           torch.full((1, 1, 1, 4), .6))
    bank = ReferenceBank(ids=torch.tensor([[200, 201]]), values=torch.full((1, 2, 4), .6),
                         valid=torch.tensor([[True, False]]), relations=torch.zeros(1, 2, dtype=torch.bool),
                         query=torch.zeros(1, 4), predicted=torch.zeros(1, dtype=torch.bool),
                         types=types, orders=torch.tensor([[1, 1]]))
    like = torch.full((1, 1, 4), .4)
    values, ids, orders, timelines = reachable(source, bank, like)
    assert ids.tolist() == [[100, -1, 200, -1, 300]]
    assert orders.tolist() == [[1, -1, 1, -1, 1]] and timelines.tolist() == [[2, 0, 0, 0, 0]]
    # The discourse alone without a bank.
    assert reachable(source, None, like)[1].tolist() == [[100, -1]]
    points, menu_ids, places, valid = chunks.bind_menu(state, like, discourse=(values, ids, orders, timelines))
    assert menu_ids[valid].tolist() == [0, 100, 200, 300]
    assert places[0, 0, :6].tolist() == [-1, 0, 1, 2, 3, 4]


def test_close_keeps_one_node_and_leaves_the_state_it_was_given():
    state = chunks.empty(1, 8, 4)
    state, recent = put(state, .2, identity=80)
    state, older = put(state, .4)
    state, top = put(state, .6)
    initial = (tuple(value.detach().clone() for value in state),)
    refs = torch.tensor([[[chunks.OCCURRENCE,123],[0,0]]])
    stamp = torch.tensor([[1.,2.,3.,4.]])
    kept = chunks.keep_close(state, torch.tensor([True]), refs=refs, when=stamp)
    assert kept[1].item() == 1
    assert int(kept[chunks.STACK][0,top]) == 0
    assert int(chunks.held(kept).sum()) == 1
    assert kept[0][0,older].eq(0).all() and kept[0][0,recent].eq(0).all()
    torch.testing.assert_close(kept[chunks.REFS][0,top], refs)
    torch.testing.assert_close(kept[chunks.WHEN][0,top], stamp)
    assert initial[0][1].item() == 3
    assert initial[0][chunks.REFS].eq(0).all()


def test_identity_pool_is_fixed_releases_at_promotion_and_rejects_old_layout():
    from Memory import MediumTermMemory
    pool = MediumTermMemory(2, n_vectors=90)
    value = torch.tensor([.1,.3,.5,.7])
    # A place: the same four wires on every axis.
    place = value.repeat(WHERE_WIRES // AXIS_WIRES)
    first, second, third = [('ltm','fixture',i) for i in (1,2,3)]
    pointer = pool.transient_ids.data_ptr()
    pool.open(first, kind=7, when=1, value=value, where=place)
    pool.bind(first, second, kind=7, when=2, value=value, where=place.flip(0))
    assert pool.entries[first].transient == 90
    assert pool.token_of(90) == first
    torch.testing.assert_close(pool.entries[first].where, place.flip(0))
    pool.promote(first, 22)
    assert pool.entries[first].transient is None
    assert not pool.transient_used.any()
    pool.open(third, kind=7, when=3, value=value)
    assert pool.entries[third].transient == 90
    state = pool.state()
    restored = MediumTermMemory(2, n_vectors=90)
    restored.restore(state)
    assert restored.token_of(90) == third
    # The refusal no longer lists the versions it reads (80150fc8da); the
    # layout before version 8 is still refused.
    with pytest.raises(ValueError, match='unsupported MTM transient pool version'):
        restored.restore(dict(state, version=7))
    restored.forget(third)
    assert not restored.transient_used.any()
    assert pool.transient_ids.data_ptr() == pointer


def test_published_identity_names_its_mention_and_refresh_keeps_its_stamp():
    from ChunkJournal import ChunkJournal
    journal = ChunkJournal((),(),pool_capacity=2,percept_band=(4,PERCEPT,PERCEPT))
    gate = torch.tensor([True])
    where,when = torch.tensor([[.2,.4,.6,.8]]).repeat(1,WHERE_WIRES // AXIS_WIRES),torch.tensor([[.1,.3,.5,.7]])
    state,mention = chunks.deposit(chunks.empty(1,8,PERCEPT),torch.zeros(1,PERCEPT),gate,where=where,when=when)
    identity,timeline = torch.tensor([80]),torch.tensor([0])
    state = journal.publish(state,identity,timeline,torch.full((1,PERCEPT),.25),gate)
    # The first publication names the mention, which takes the identity's
    # value under its own stamp; nothing is placed beside it.
    index = int((state[chunks.IDENTITY][0] == 80).nonzero()[0])
    assert index == int(mention) and int(chunks.held(state).sum()) == 1
    assert bool(chunks.named(state)[0,index])
    torch.testing.assert_close(state[0][0,index,:4],torch.full((4,),.25))
    torch.testing.assert_close(state[0][0,index,4:],torch.cat((where,when),-1)[0])
    age = state[chunks.READ][0,index].clone()
    state = journal.publish(state,identity,timeline,torch.full((1,PERCEPT),.75),gate)
    assert state[chunks.READ][0,index] > age
    torch.testing.assert_close(state[0][0,index,:4],torch.full((4,),.75))
    torch.testing.assert_close(state[0][0,index,4:],torch.cat((where,when),-1)[0])


def test_publication_and_refresh_choose_the_field_beside_a_recent_sentence():
    from ChunkJournal import ChunkJournal,read_identity
    journal = ChunkJournal((),())
    gate = torch.tensor([True])
    state = chunks.empty(1,8,4)
    state,_ = chunks.deposit(state,torch.full((1,4),.1),gate,identity=80,
        refs=torch.tensor([[[chunks.OCCURRENCE,42],[0,0]]]),named=True)
    state,_ = chunks.deposit(state,torch.full((1,4),.3),gate,identity=80,
        refs=torch.tensor([[[chunks.IDENTITY_REF,80],[0,0]]]),named=True)
    state,head = chunks.deposit(state,torch.full((1,4),.3),gate,identity=80)
    state = journal.publish(state,torch.tensor([80]),torch.tensor([0]),torch.full((1,4),.8),gate)
    state,actual = chunks.refresh(state,head[:,None])
    torch.testing.assert_close(actual,torch.full((1,1,4),.8))
    current,found,index = read_identity(state,torch.tensor([[80]]),torch.tensor([[0]]))
    assert found.all() and int(index) == 1
    torch.testing.assert_close(current,actual)
    torch.testing.assert_close(state[0][0,0],torch.full((4,),.1))


def test_stm_construction_bounds_are_loud_and_soft_reset_clears_the_tree():
    from Memory import ShortTermMemory
    memory = ShortTermMemory(batch=2, capacity=8, concept_dim=4)
    state, _ = put(memory.state, .3, identity=9)
    state, _ = put(state, .6)
    memory.set_state(state)
    memory.begin_forward(2)
    assert memory._depth.eq(0).all()
    assert memory._buffer.ne(0).any(-1).sum() == 0
    with pytest.raises(ValueError, match='nStreams'):
        memory.ensure_batch(3)
    with pytest.raises(ValueError, match='stmCapacity'):
        memory.ensure_capacity(9)


def test_reduce_retains_the_head_percept_in_buffer_and_sidecars():
    from types import SimpleNamespace
    from chunk_fixtures import Walk,choice
    walk = Walk((SimpleNamespace(method_name='product',head_role=1),),())
    walk.journal.percept_band = (4,PERCEPT,PERCEPT)
    state = walk.empty(torch.zeros(2,PERCEPT),1)
    state = walk.shift(state,torch.full((2,PERCEPT),.2),word=1,index=0)
    state = walk.shift(state,torch.full((2,PERCEPT),.4),word=2,index=1)
    stm = list(state[0])
    head = chunks.stack_indices(stm)[:,1]
    where = torch.tensor([[.1,.2,.3,.4]]).repeat(1,WHERE_WIRES // AXIS_WIRES).expand(2,-1)
    when = torch.tensor([[.5,.6,.7,.8]]).expand(2,-1)
    stm[chunks.WHERE] = chunks.write(stm[chunks.WHERE],head,where,torch.ones(2,dtype=torch.bool))
    stm[chunks.WHEN] = chunks.write(stm[chunks.WHEN],head,when,torch.ones(2,dtype=torch.bool))
    stm = chunks.clear(tuple(stm),torch.tensor([[True],[False]]).expand(-1,stm[0].shape[1]))
    state = (stm,*state[1:])
    selected = choice(torch.full((2,PERCEPT),.3),head=1)._replace(applied=torch.tensor([False,True]))
    state = walk.apply(state,selected,torch.zeros(2,2,PERCEPT),0)
    actual = state[0]
    index = int(chunks.at(actual)[1])
    torch.testing.assert_close(actual[0][1,index,4:],torch.cat((where,when),-1)[1])
    torch.testing.assert_close(actual[chunks.WHEN][1,index],when[1])
    for before,after in zip(stm,actual):
        torch.testing.assert_close(before[0],after[0],rtol=0,atol=0)


def test_metadata_prefix_writes_preserve_the_constructed_stream_extent():
    from Memory import ShortTermMemory
    from ChunkJournal import empty_scope
    memory = ShortTermMemory(batch=4,capacity=8,concept_dim=4)
    # The places of the tree: the pool (stmNodes).
    P = memory.nodes
    # The deepest depth is a scalar read on the host only when asked for
    # (bed4be1fee): a tensor until then, and no stream's extent.
    def extents():
        return {name:value.shape for name,value in memory.__dict__.items()
                if name.startswith('_live_') and torch.is_tensor(value) and name != '_live_max_depth_host'}
    shapes = extents()
    memory._clause_state = empty_scope(memory._buffer)+7
    memory._wholes = torch.full((4,P,5),9,dtype=torch.long)
    memory._last_unary = torch.full((4,P),11,dtype=torch.long)
    memory._unary_history_depth = torch.full((4,),3,dtype=torch.long)
    memory.begin_forward(3)
    memory._clause_state = torch.zeros(3,P,2,dtype=torch.long)
    memory._wholes = torch.zeros(3,P,3,dtype=torch.long)
    memory._last_unary = torch.zeros(3,P,dtype=torch.long)
    memory._unary_history_depth = torch.zeros(3,dtype=torch.long)
    assert memory._live_clause_state[3].eq(7).all() == False  # reference column began at -1
    assert memory._live_clause_state[3,:,1].eq(6).all()
    assert memory._live_wholes[3].eq(9).all()
    assert memory._live_last_unary[3].eq(11).all()
    assert memory._live_unary_history_depth[3] == 3
    memory.begin_forward(4)
    assert memory.ensure_clause_state().shape == (4,P,2)
    assert memory.ensure_whole_state().shape == (4,P,3)
    assert shapes == extents()
    with pytest.raises(ValueError,match='provenance width'):
        memory._clause_state = torch.zeros(4,P,15,dtype=torch.long)


@pytest.mark.parametrize("size", [1, 3, 8, 17, 32, 33])
def test_descendant_closure_keeps_shared_edges_cycles_and_empty_starts(size):
    from TemporaryPools import BindSymbolLinks
    children = torch.full((3, size, 2), -1, dtype=torch.long)
    children[:, :-1, 0] = torch.arange(1, size)
    children[0, -1, 1] = 0
    children[:, 0, 1] = size - 1
    start = torch.zeros(3, size, dtype=torch.bool)
    start[0, size // 2] = start[1, 0] = True
    expected = torch.ones_like(start)
    expected[2] = False
    assert torch.equal(BindSymbolLinks.reachable(children, start), expected)


@pytest.mark.device('mps' if torch.backends.mps.is_available() else 'cpu')
def test_metal_descendants_match_cpu_on_a_full_pool():
    from TemporaryPools import BindSymbolLinks
    links = torch.randint(-1, 512, (8, 512, 2), device='cpu')
    start = torch.rand(8, 512, device='cpu') > .95
    start[0] = False
    # A long path, a shared descendant and a cycle.
    start[1] = False
    start[1, 0] = True
    links[1, :-1, 0] = torch.arange(1, 512)
    links[1, -1, 0] = 0
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    actual = BindSymbolLinks.reachable(links.to(device), start.to(device)).cpu()
    assert actual[1].all() and not actual[0].any()
    assert torch.equal(BindSymbolLinks.reachable(links, start), actual)
