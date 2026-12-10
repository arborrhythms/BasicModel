from action_fixtures import action_with_basis
"""Fixed-operation timeline certificates; no claim of learned modal attachment."""
from chunk_fixtures import context as chunk_context
from copy import deepcopy

import pytest
import torch

from Memory import MediumTermMemory
from MeaningKernels import MeaningAction
from ModalLearning import observe
from Layers import Error


def same(actual, expected):
    if torch.is_tensor(actual):
        torch.testing.assert_close(actual, expected)
    elif __import__('dataclasses').is_dataclass(actual):
        assert type(actual) is type(expected)
        for field in __import__('dataclasses').fields(actual):
            same(getattr(actual,field.name),getattr(expected,field.name))
    elif isinstance(actual, dict):
        assert actual.keys() == expected.keys()
        for key in actual:
            same(actual[key], expected[key])
    elif isinstance(actual, (tuple,list)):
        assert len(actual) == len(expected)
        for a,b in zip(actual,expected):
            same(a,b)
    else:
        assert actual == expected


def address(number):
    from Memory import Ideas
    ADDRESS_DOMAIN = 'stm-v1'
    return 'ltm', ADDRESS_DOMAIN, number


def pool():
    result = MediumTermMemory()
    from memory_fixtures import attach, put
    owner, store = attach(result, 8, 'timeline-unit')
    result._fixture_owner, result._fixture_store = owner, store
    for number, level in ((1,.2),(2,.3),(3,.4),(4,.5)):
        put(store, address(number), torch.full((8,), level))
    result.open(address(1), kind=11, when=1, value=torch.full((8,), .2))
    return result


def test_alternative_only_identity_has_no_actual_value():
    p = pool()
    p.alternative_mention(address(1))
    branch = p.alternative(address(1), when=1)
    assert p.member_references(address(1)) == ()
    torch.testing.assert_close(p.value_of(address(1)), torch.zeros(8), rtol=0, atol=0)
    torch.testing.assert_close(p.value_of(address(1), timeline=branch), torch.full((8,), .2))
    restored = MediumTermMemory()
    restored._owner = p._owner
    restored.restore(p.state())
    torch.testing.assert_close(restored.value_of(address(1)), torch.zeros(8), rtol=0, atol=0)
    torch.testing.assert_close(restored.value_of(address(1), timeline=branch), torch.full((8,), .2))


def test_no_modifier_keeps_one_actual_timeline_and_legacy_checkpoints_load():
    p = pool()
    p.event(address(1), address(2), verb=12, role=0, when=2, before=torch.full((8,), .2))
    entry = p.entries[address(1)]
    assert len(entry.timelines) == 1 and entry.timelines[0].events == entry.events
    assert not hasattr(entry.timelines[0], 'value') and not hasattr(entry, 'value')
    saved = p.state()
    for version in (1, 2, 3, 4):
        legacy = deepcopy(saved)
        legacy['version'] = version
        for row in legacy['entries']:
            events = row.pop('timelines')[0]
            row.update(events=tuple(event[:7 if version == 4 else 4] for event in events), value=p.value_of(entry))
        restored = MediumTermMemory()
        restored._owner = p._owner
        with pytest.raises(ValueError,match="version"):
            restored.restore(legacy)
        restored.restore(saved)
        assert len(restored.entries[address(1)].timelines) == 1
        torch.testing.assert_close(restored.value_of(address(1)), p.value_of(entry))
        for actual, expected in zip(restored.entries[address(1)].events, entry.events, strict=True):
            assert actual.occurrence == expected.occurrence
            torch.testing.assert_close({k: v for k, v in vars(actual).items() if k != 'occurrence'},
                {k: v for k, v in vars(expected).items() if k != 'occurrence'})


def test_alternative_continues_one_identity_and_preserves_the_actual_prefix():
    p = pool()
    p.event(address(1), address(2), verb=12, role=0, when=2, before=torch.full((8,), .2))
    actual = p.entries[address(1)]
    branch = p.alternative(address(1), when=3)
    assert branch == 1 and p.entries[address(1)].timelines[branch].events == actual.events
    p.event(address(1), address(3), verb=13, role=0, when=3, timeline=branch, before=torch.full((8,), .3))
    assert p.alternative(address(1), when=4) == branch
    p.event(address(1), address(4), verb=14, role=0, when=4, timeline=branch, before=torch.full((8,), .4))
    entry = p.entries[address(1)]
    assert len(p.entries) == 1 and entry.count == actual.count and entry.occurrences == actual.occurrences
    assert entry.events == actual.events and len(entry.timelines[1].events) == 3
    torch.testing.assert_close(p.value_of(entry), p.value_of(actual))
    torch.testing.assert_close(p.value_of(entry, timeline=1), torch.full((8,), .5))
    assert p.token_of(address(4)) == address(1)
    p.forget(address(3))
    assert [event.occurrence for event in p.entries[address(1)].timelines[1].events] == [address(2), address(4)]
    p.forget(address(1))
    assert not p.entries and not p.names


def test_timeline_checkpoint_copies_and_validates_the_whole_pool_atomically():
    p = pool()
    branch = p.alternative(address(1), when=2)
    p.event(address(1), address(2), verb=12, role=0, when=2, timeline=branch,
        before=torch.full((8,), .2), modifiers=(torch.full((8,), .4),))
    saved = p.state()
    restored = MediumTermMemory()
    restored._owner = p._owner
    restored.restore(saved)
    same(restored.state(), saved)
    saved['entries'][0]['timelines'][1][0][4].zero_()
    assert p.value_of(address(1), timeline=1).sum() > 0
    bad = p.state()
    bad['entries'][0]['timelines'][1][0][4][0] = float('nan')
    before = restored.state()
    with pytest.raises(ValueError):
        restored.restore(bad)
    same(restored.state(), before)


def test_equal_time_teacher_uses_only_defined_coordinates_once_and_defers_its_graph():
    p = pool()
    action = action_with_basis(8, modifier=True)
    actual = torch.tensor([.2, .3, 0., .4, .2, .3, 0., .4])
    after = torch.tensor([.3, .4, .8, .5, .3, .4, .8, .5])
    modifier = torch.full((8,), .2)
    from memory_fixtures import put
    put(p._fixture_store, address(5), actual)
    put(p._fixture_store, address(6), after)
    p.event(address(1), address(5), verb=12, role=0, when=7, before=torch.full((8,), .2))
    branch = p.alternative(address(1), when=7)
    p.event(address(1), address(6), verb=13, role=0, when=7, timeline=branch,
        before=actual, modifiers=(modifier,))
    records, errors = [], Error()
    report = observe(action, p, (address(1),))
    assert len(report) == 1 and report[0]['defined'] == 6 and report[0]['when'] == 7
    assert errors.total(objective='reconstruction') is None and not records
    assert action.readout.grad is None
    from ModalLearning import residual
    assert report[0]['error'] == float(residual(action, actual, after, (modifier,)).detach())
    assert observe(action, p, (address(1),)) == []
    assert not records


def test_a_modifier_without_an_equal_time_alternative_teaches_nothing():
    p = pool()
    action = action_with_basis(8, modifier=True)
    p.event(address(1), address(2), verb=12, role=0, when=7, before=torch.full((8,), .2))
    assert observe(action, p, (address(1),)) == []
    branch = p.alternative(address(1), when=8)
    p.event(address(1), address(3), verb=13, role=0, when=8, timeline=branch,
        before=torch.full((8,), .2), modifiers=(torch.full((8,), .2),))
    assert observe(action, p, (address(1),)) == []


def recording(f, tree, frames=()):
    """Modal continuations explicitly bind the second prepended entry."""
    from chunk_fixtures import record
    branches,number = [],0
    def modal(node):
        return isinstance(node,tuple) and (node[0] == 'modifier' or any(modal(child) for child in node[1:]))
    def visit(node,alternative=False):
        nonlocal number
        if not isinstance(node,tuple):
            return
        name,*children = node
        for index,child in enumerate(children):
            visit(child,alternative or (name == 'modifier' and index == 0) or
                  (name == 'change' and index == 0 and len(children)>1 and modal(children[1])))
        if name == 'bind':
            if alternative:
                branches.append(number)
            number += 1
    visit(tree)
    return record(f,tree,frames=frames,branch_binds=branches,names=('subject',))[0]



def fixture(monkeypatch):
    from types import SimpleNamespace
    from test_clause_acceptance import SentenceFixture
    from chunk_fixtures import declare_compose
    f = SentenceFixture(monkeypatch)
    # Modal timelines are the retired modifier rule's own behaviour, over
    # the retired clause and verb-phrase rules; this fixture declares them.
    declare_compose(f, 'change', 'verb', 'modifier')
    # The actions act on the fixture's concept, cs.nDim wide (_D).
    width = f.cs.nDim
    verb, modifier = action_with_basis(width,capacity=2), action_with_basis(width,modifier=True)
    with torch.no_grad():
        # A readout row sums the concept's wires. These are the spectra of
        # the fixture's 8-wide concept (.2 and .15 to a wire), kept as the
        # concept widens: 1.6 and 1.2 over the row.
        verb.readout.fill_(1.6 / width)
        modifier.readout.fill_(1.2 / width)
    for word,value in (('subject',.2),('move',.3),('shift',.4)):
        symbol=f.noun(word, order=int(word == 'subject'))
        with torch.no_grad():
            f.cs.similarity_codebook.W[f.cs._concept_row_of(symbol)].fill_(value)
    from chunk_fixtures import higher_word
    higher_word(f, 'subject')
    f.ops['change']=SimpleNamespace(compose=lambda a,b:verb(a,b))
    f.ops['modifier']=SimpleNamespace(compose=lambda a,b:modifier(a,b))
    f.ops['lower_unary']=SimpleNamespace(compose=lambda a:a)
    return f,verb,modifier


def close(f, program, frames=(), *, position=0, actions=(None,None), question=False, evidence=None):
    from dataclasses import replace
    from ClauseJournal import finish_clause
    from ReferenceContext import SituationAddress
    clause=finish_clause(f.language,program,registry=f.registry)
    if question:
        from ThoughtReferences import with_slots, open_slots
        clause=replace(clause,evidence=(0., 0.), meaning=with_slots(clause.meaning,
            open_slots(clause.meaning), pair=(0., 0.), source_evidence=(0., 0.)))
    if evidence is not None:
        clause=replace(clause,evidence=evidence)
    resolver=f.cs.components.reference_close
    plan=resolver.preview(clause,chunk_context(resolver, frames), stream=0)
    kept=resolver.prepare(clause,plan)
    written={}
    row=f.store.write_clause(kept,written_rows=written,)
    resolver.commit(plan,row,written,document='timeline',position=position,training=False,
                    verb_action=actions[0],modifier_action=actions[1])
    frame=SituationAddress(f.store.occurrence_of(row),symbols=written.get(('symbols',id(kept)),()),
        activations=written.get(('activations',id(kept)),())).read(f.store)
    return kept,frame,row,written


@pytest.mark.parametrize('post', (False,True))
def test_modal_bracketings_write_only_an_idea_and_preserve_the_actual(monkeypatch,post):
    f,verb,modifier=fixture(monkeypatch)
    subject=('lower_unary','subject')
    subject_value=f.registry._payload(('sym',f.words['subject'][1])).detach().clone()
    # The current kind and the existing member chosen one order down are
    # distinct readings. A modal event uses that selected member's point.
    wid, kind=f.words['subject']
    member, = (cid for cid in f.cs.definitions.objects(wid)
               if f.cs._concept_source_order(cid) == f.cs._concept_source_order(kind)-1)
    event_subject=f.registry._payload(('sym',member)).detach().clone()
    move_value=f.registry._payload(('sym',f.words['move'][1])).detach().clone()
    shift_value=f.registry._payload(('sym',f.words['shift'][1])).detach().clone()
    tree=('modifier',('change',subject,'move'),'shift') if post else ('change',subject,('modifier','move','shift'))
    program=recording(f,tree)
    clause,frame,row,written=close(f,program,actions=(verb,modifier))
    pool=f.cs.mtm
    assert len(pool.entries)==1
    token,entry=next(iter(pool.entries.items()))
    assert clause.order>=1 and f.store.order_of_row(row)>=1
    assert not entry.events and len(entry.timelines)==2
    assert len(entry.timelines[1].events)==1
    assert not any(f.store.order_of_row(f.store.location(event.occurrence))==0 for event in entry.timelines[1].events)
    torch.testing.assert_close(f.cs.mtm.value_of(entry),subject_value)
    expected=(modifier(verb(event_subject,move_value),shift_value) if post else
              verb(event_subject,modifier(move_value,shift_value)))
    torch.testing.assert_close(f.cs.mtm.value_of(entry, timeline=1),expected)
    assert pool.token_of(entry.timelines[1].events[0].occurrence)==token
    assert any(pool.token_of(use)==token for use in entry.occurrences)


@pytest.mark.parametrize('post',(False,True))
def test_second_modal_acts_on_the_open_branch_and_bind_still_reads_actual(monkeypatch,post):
    f,verb,modifier=fixture(monkeypatch)
    def tree(subject):
        return ('modifier',('change',subject,'move'),'shift') if post else ('change',subject,('modifier','move','shift'))
    _,frame,_,_=close(f,recording(f,tree(('lower_unary','subject'))),actions=(verb,modifier))
    token,entry=next(iter(f.cs.mtm.entries.items()))
    before=f.cs.mtm.value_of(entry, timeline=1).clone()
    program=recording(f,tree(('bind','subject')),(frame,))
    bind=next(i for i,(kind,local,_) in enumerate(program.actions.tolist())
              if kind==1 and f.binary[local].method_name=='bind')
    torch.testing.assert_close(program.operation_values[bind,1],before)
    _,_,_,_=close(f,program,(frame,),position=1,actions=(verb,modifier))
    updated=f.cs.mtm.entries[token]
    assert sum(entry.refinement.get('member_kind', 'reference') == 'reference' for entry in f.cs.mtm.entries.values())==1 and len(updated.timelines)==2
    assert len(updated.timelines[1].events)==2 and not updated.events
    torch.testing.assert_close(f.cs.mtm.value_of(updated),f.cs.mtm.value_of(entry))
    width=f.cs.nDim
    expected=(modifier(verb(before,torch.full((width,),.3)),torch.full((width,),.4)) if post else
              verb(before,modifier(torch.full((width,),.3),torch.full((width,),.4))))
    torch.testing.assert_close(f.cs.mtm.value_of(updated, timeline=1),expected)


def test_modal_aliases_preserve_actuality_after_restore_and_forgetting(monkeypatch):
    f, verb, modifier = fixture(monkeypatch)
    tree = ('modifier', ('change', ('lower_unary', 'subject'), 'move'), 'shift')
    _, frame, _, _ = close(f, recording(f, tree), actions=(verb, modifier))
    token, entry = next(iter(f.cs.mtm.entries.items()))
    actual = f.cs.mtm.value_of(entry).clone()
    branch = f.cs.mtm.value_of(entry, timeline=1).clone()
    assert not torch.equal(actual, branch)
    saved = f.cs.mtm.state()
    restored = MediumTermMemory(capacity=f.cs.mtm.capacity, horizon=f.cs.mtm.horizon,
        n_vectors=f.cs.nVectors, field_width=f.cs.mtm.field_width,
        match_part=f.cs.mtm.match_part, mint_count=f.cs.mtm.mint_count)
    restored._owner = f.cs.mtm._owner
    restored.restore(saved)
    torch.testing.assert_close(restored.value_of(token), actual)
    torch.testing.assert_close(restored.value_of(token, timeline=1), branch)
    mention, = restored.entries[token].refinement['alternative_mentions']
    assert restored.token_of(mention) == token
    restored.forget(mention)
    assert not restored.entries[token].refinement['alternative_mentions']
    torch.testing.assert_close(restored.value_of(token), actual)


@pytest.mark.parametrize('post',(False,True))
def test_fixed_query_reads_event_order_and_never_asserts_the_question(monkeypatch,post):
    from ThoughtClosing import closing_question
    from ThoughtReferences import bindings
    from Queries import ThoughtLTMCapability
    from QueryWork import QueryWorkBudget
    f,verb,modifier=fixture(monkeypatch)
    actual=('change',('lower_unary','subject'),'move')
    _,first,actual_row,_=close(f,recording(f,actual),evidence=(.8,0.))
    subject=('bind','subject')
    tree=('modifier',('change',subject,'move'),'shift') if post else ('change',subject,('modifier','move','shift'))
    _,second,idea_row,_=close(f,recording(f,tree,(first,)),(first,),position=1,evidence=(.7,0.))
    token,entry=next(iter(f.cs.mtm.entries.items()))
    reader=ThoughtLTMCapability(store=lambda:f.store,equal=lambda a,b:1.,tau_id=.9)
    for n,query_tree,expected in ((2,('change',subject,'move'),actual_row),(3,tree,idea_row)):
        c,_,row,written=close(f,recording(f,query_tree,(second,)),(second,),position=n,question=True)
        question=closing_question(c.meaning,c,store=f.store,written_rows=written)
        assert bindings(question)['_query_event'][2] == c.order
        subject_ref = f.store.raw_meaning_of(row).role_refs[0]
        assert f.store.order_of_row(row) == f.store.order_of_row(f.store.location(subject_ref))
        found=reader.best_match(question,max_records=64,work=QueryWorkBudget(256))
        assert found['witnesses']==(f.store.occurrence_of(expected),)
        current=f.cs.mtm.entries[token]
        assert len(current.events)==1 and len(current.timelines[1].events)==2
        torch.testing.assert_close(f.cs.mtm.value_of(current),f.cs.mtm.value_of(entry))
        torch.testing.assert_close(f.cs.mtm.value_of(current, timeline=1),f.cs.mtm.value_of(entry, timeline=1))
    # Equal initial state values do not make different predicates witnesses.
    from dataclasses import replace
    data=bindings(question)
    subject_ref,_,order=data['_query_event']
    data['_query_event']=(subject_ref,f.words['shift'][1],order)
    missing=reader.best_match(replace(question,bindings=data),max_records=64,work=QueryWorkBudget(256))
    assert not missing['witnesses'] and missing['support_true']==missing['support_false']==0
    unknown=reader.truth_evidence(question,max_records=0,work=QueryWorkBudget(0))
    assert unknown['support_true']==0 and unknown['incomplete']==('timeline_read_limit',)


def test_some_every_include_actual_and_use_both_lanes(monkeypatch):
    from dataclasses import replace
    from Meaning import ConceptualMeaning
    from Queries import ThoughtLTMCapability
    from QueryWork import QueryWorkBudget
    f,_,_=fixture(monkeypatch)
    _,frame,row,_=close(f,recording(f,('change',('lower_unary','subject'),'move')),evidence=(.8,.2))
    token,entry=next(iter(f.cs.mtm.entries.items()))
    # Open an alternative at the same subject value with no event yet.
    branch=f.cs.mtm.alternative(token,when=10)
    from Memory import Timeline
    f.cs.mtm.entries[token]=replace(f.cs.mtm.entries[token],timelines=(entry.timelines[0],Timeline(())))
    q=replace(ConceptualMeaning.from_description(f.cs.mtm.value_of(entry)),bindings={
        '_query_event':(token,entry.events[0].verb,1)})
    reader=ThoughtLTMCapability(store=lambda:f.store,equal=lambda a,b:1.,tau_id=.9)
    possible=reader.existence_evidence(q,max_records=32,work=QueryWorkBudget(64))
    necessary=reader.truth_evidence(q,max_records=32,work=QueryWorkBudget(64))
    assert possible['support_true']==pytest.approx(.8) and possible['support_false']==0
    assert necessary['support_true']==0 and necessary['support_false']==pytest.approx(.2)
    for event in entry.events:
        f.cs.mtm.event(token,event.occurrence,verb=event.verb,role=0,when=10,timeline=branch)
    necessary=reader.truth_evidence(q,max_records=32,work=QueryWorkBudget(64))
    assert necessary['support_true']==pytest.approx(.8) and necessary['support_false']==pytest.approx(.2)


def test_promotion_folds_only_actual_events_and_document_end_keeps_ideas(monkeypatch):
    from MemoryConsolidation import consolidate
    f,verb,modifier=fixture(monkeypatch)
    _,frame,actual_row,_=close(f,recording(f,('change',('lower_unary','subject'),'move')),evidence=(1.,0.))
    token,entry=next(iter(f.cs.mtm.entries.items()))
    actual_value=f.store.slots[actual_row].clone()
    tree=('change',('bind','subject'),('modifier','move','shift'))
    ideas=[]
    for position in (1,2):
        _,frame,row,_=close(f,recording(f,tree,(frame,)),(frame,),position=position)
        # This direct resolver fixture supplies the model's per-sentence
        # promotion boundary after the close and its placement work.
        from FamiliarTier import promote_candidates
        promote_candidates(f.cs)
        ideas.append(f.store.occurrence_of(row))
    entry=f.cs.mtm.entries[token]
    assert entry.symbol is not None and len(entry.occurrences)==3
    promoted_row = f.cs._concept_row_of(entry.symbol)
    from ConceptPlacement import seed
    torch.testing.assert_close(f.cs.similarity_codebook.W[promoted_row],
                               seed(entry.symbol, f.cs.similarity_codebook.W[promoted_row]))
    torch.testing.assert_close(f.cs.similarity_codebook.trust.content[promoted_row], actual_value)
    assert f.cs.mtm.value_of(entry, timeline=1).ne(actual_value).any()
    rows,bank=f.store.slots.clone(),f.cs.similarity_codebook.W.clone()
    consolidate(f.cs,f.store)
    assert token in f.cs.mtm.entries and f.cs.mtm.names
    for stream in tuple(f.cs.mtm.closes):
        for _ in range(f.cs.mtm.horizon + 1):
            f.cs.mtm.close(f.store,stream=stream)
    assert not f.cs.mtm.entries and not f.cs.mtm.names
    assert all(f.store.order_of_row(f.store.location(ref))>=1 for ref in ideas)
    torch.testing.assert_close(f.store.slots,rows)
    torch.testing.assert_close(f.cs.similarity_codebook.W,bank)


@pytest.mark.parametrize('compiled',(False,True))
def test_post_attachment_rolls_back_resolution_and_preserves_pathwise_derivatives(compiled):
    from types import SimpleNamespace
    from chunk_fixtures import Walk,choice,value
    from ChunkJournal import RESOLVED
    walk=Walk((SimpleNamespace(method_name='change',clause_form='S',head_role=2),
               SimpleNamespace(method_name='modifier',head_role=1),
               SimpleNamespace(method_name='bind',head_role=1)),())
    def run(first,scale,modifier):
        state=walk.empty(first,16)
        state=walk.shift(state,first,word=101,index=0,resolved=False)
        state=walk.apply(state,choice(first,local=2,bind=True),torch.stack((first,first*0),1),0)
        state=walk.shift(state,first*0+.3,word=202,index=1,order=0)
        state=walk.apply(state,choice(first*scale,local=0,head=2,order=0),torch.stack((first,first*0+.3),1),1)
        state=walk.shift(state,first*0+.4,word=303,index=2,order=0)
        return walk.apply(state,choice(first*scale*modifier,local=1),torch.stack((first*scale,first*0+.4),1),2)
    if compiled:
        run=torch.compile(run,backend='aot_eager',fullgraph=True)
    first=torch.tensor([[.2,.3]],requires_grad=True)
    scale,modifier=torch.tensor(.6,requires_grad=True),torch.tensor(.4,requires_grad=True)
    state=run(first,scale,modifier)
    torch.testing.assert_close(value(state,512),first)
    assert state[2][0,1,12+RESOLVED-2]==0 and state[2][0,1,11]==1 and state[2][0,2,8]==1
    branch=value(state,512,1)
    torch.testing.assert_close(branch,first*scale*modifier)
    branch.sum().backward()
    torch.testing.assert_close(first.grad,torch.full_like(first,.24))
    torch.testing.assert_close(scale.grad,first.detach().sum()*modifier.detach())
    torch.testing.assert_close(modifier.grad,first.detach().sum()*scale.detach())



def test_post_attachment_preserves_a_later_independent_actual_write(monkeypatch):
    f,verb,modifier=fixture(monkeypatch)
    tree=('modifier',('change',('lower_unary','subject'),'move'),
                    ('change',('bind','subject'),'move'))
    program=recording(f,tree)
    lifts=[i for i,(kind,op,_) in enumerate(program.actions.tolist())
           if kind==1 and f.binary[op].method_name=='change']
    expected=program.operation_values[lifts[-1],2]
    close(f,program,actions=(verb,modifier))
    entry=next(iter(f.cs.mtm.entries.values()))
    assert len(entry.events)==1 and len(entry.timelines[1].events)==1
    torch.testing.assert_close(f.cs.mtm.value_of(entry),expected)


def test_retained_idea_keeps_its_subject_reference_after_token_expiry(monkeypatch):
    from dataclasses import replace
    from Meaning import ConceptualMeaning
    from Queries import ThoughtLTMCapability
    from QueryWork import QueryWorkBudget
    f,_,_=fixture(monkeypatch)
    _,frame,row,_=close(f,recording(f,('change',('lower_unary','subject'),('modifier','move','shift'))),
                         evidence=(.9,0.))
    token,entry=next(iter(f.cs.mtm.entries.items()))
    query=replace(ConceptualMeaning.from_description(f.store.slots[row]),
        bindings={'_query_event':(token,entry.timelines[1].events[-1].verb,1)})
    assert token in f.cs.mtm.entries
    for stream in tuple(f.cs.mtm.closes):
        for _ in range(f.cs.mtm.horizon + 1):
            f.cs.mtm.close(f.store,stream=stream)
    reader=ThoughtLTMCapability(store=lambda:f.store,equal=lambda a,b:1.,tau_id=.9)
    found=reader.best_match(query,max_records=64,work=QueryWorkBudget(256))
    assert found['witnesses'] == () and found['support_true'] == 0.
    assert 'compressed_event_detail_unavailable' in found['incomplete']
    # Compression retains identity and content, but no predicate derivation
    # from which an expired timeline's verb could be authenticated.
    assert f.store.raw_meaning_of(row).role_refs[0] == token
    content = f.store.cued_rows(replace(query, bindings={}), references=(f.store.occurrence_of(row),),
        max_candidates=64, work=QueryWorkBudget(256))
    recalled, = (item for item in content['value'] if item['occurrence'] == f.store.occurrence_of(row))
    assert recalled['match'] == 0.  # An address alone supplies no extension relevance.
    assert recalled['evidence'][0] == pytest.approx(.9)



@pytest.mark.parametrize('modal',(False,True))
def test_bound_idea_has_both_value_and_retained_identity_reference(monkeypatch,modal):
    f,_,_=fixture(monkeypatch)
    _,frame,_,_=close(f,recording(f,('change',('lower_unary','subject'),'move')))
    token,entry=next(iter(f.cs.mtm.entries.items()))
    vp=('modifier','move','shift') if modal else 'move'
    program=recording(f,('change',('bind','subject'),vp),(frame,))
    bind=next(i for i,(kind,op,_) in enumerate(program.actions.tolist())
              if kind==1 and f.binary[op].method_name=='bind')
    torch.testing.assert_close(program.operation_values[bind,1],f.cs.mtm.value_of(entry))
    clause,_,row,_=close(f,program,(frame,),position=1)
    updated=f.cs.mtm.entries[token]
    mention=updated.occurrences[-1]
    reading=f.store.raw_meaning_of(f.store.location(mention)).role_refs[0]
    root=f.store.raw_meaning_of(row).role_refs[0]
    assert f.cs.mtm.token_of(mention)==token and f.cs.mtm.token_of(root)==token
    assert (clause.order > 0) == modal
    assert f.store.order_of_row(row) == f.store.order_of_row(f.store.location(mention))


def test_modal_object_role_keeps_its_own_state(monkeypatch):
    f,_,_=fixture(monkeypatch)
    from chunk_fixtures import higher_word
    f.noun('object', order=1)
    higher_word(f, 'object')
    tree=('change',('lower_unary','subject'),('modifier',('verb','move',('lower_unary','object')),'shift'))
    close(f,recording(f,tree))
    objects=[entry for entry in f.cs.mtm.entries.values()
             if any(event.role==2 for timeline in entry.timelines for event in timeline.events)]
    assert len(objects)==1
    entry=objects[0]
    assert not entry.events and len(entry.timelines)==2
    torch.testing.assert_close(f.cs.mtm.value_of(entry, timeline=1),f.cs.mtm.value_of(entry))
