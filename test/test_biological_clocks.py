import math
import torch
import pytest
from Valuation import Ledger, standardize, value, bits
from data import read_conversations


def test_judged_omission(tmp_path):
    path = tmp_path/'a.xml'
    path.write_text('<conversations><conversation><turn/><turn valence="0"/></conversation></conversations>')
    a, b = read_conversations(path, validity=True)[0]
    assert not a['observed'] and b['observed']
    assert a['valence'] == b['valence'] == 0


def test_conservation():
    assert bits([.25, .5, .25]) == [-1, 1]
    assert sum(bits([.5]*11)) == 0
    assert bits([.75, .25])[0] > 0
    assert value(-2, 1) == (1, .5, -.5)
    assert value(2, -1) == (.5, 1, .5)
    assert value(None, 1) == (0, .5, .5)
    assert standardize([1.]*100, -1, .01)[0] == 0
    for a in (1, 10):
        z, mean, scale, factor = standardize([0., 2*a]*32, 5*a, .01*a)
        assert z == 2
        assert (5*a-mean)*factor/scale == z


def test_clocks_resume_and_assignment():
    events = []
    book = Ledger('blend')
    book.emit = events.append
    book.history['U'] = [-1., 1.]*32
    def turn(lane, x, u=None, n=1):
        for k in range(n):
            book.tick([(lane, x, u, None, k, 1, torch.ones(2), k == n-1, {})], True)
    turn(0, 'A', None, 11)
    state = book.save()
    book = Ledger('blend')
    book.load(state, True)
    book.emit = events.append
    turn(0, 'B', -1, 10)
    actions = [e for e in events if e['event']=='action']
    assert [(e['w'], e['k']) for e in actions][8:12] == [(1,9),(1,10),(1,11),(2,1)]
    assert all(e['previous']=='A' for e in actions[11:])
    assert len(book.history['U']) == 65
    assert len(book.targets) == 1 and book.targets[0][-1] == -.5
    book.reset([True])
    turn(0, 'B', 0)
    assert events[-1]['previous'] is None and len(book.targets)==1


def test_shadow_exam(tmp_path, monkeypatch):
    from test_item18_expect import lesson
    import json
    model = lesson(tmp_path, monkeypatch, 'look done act activate',
                   {'attentionBudget': 10, 'fourCortices': True, 'sceneShape': '32 32 1'})
    try:
        model.eval()
        trial = [dict(text='', scene=[[2,7,0,224]], valence=1.), dict(text='a')]
        with torch.no_grad():
            model.conversation(trial)  # materialize lazy codebooks
        with torch.no_grad(), torch.random.fork_rng():
            baseline = model.conversation(trial)
            rng = torch.random.get_rng_state()
            weights = {k:t.clone() for k,t in model.named_parameters()}
        trace = tmp_path/'trace'
        model.valuation = Ledger('shadow', trace=trace)
        with torch.no_grad():
            assert model.conversation(trial) == baseline
        assert torch.equal(torch.random.get_rng_state(), rng)
        assert all(torch.equal(v,weights[k]) for k,v in model.named_parameters())
        records = [json.loads(line) for line in trace.read_text().splitlines()]
        assert [e['w'] for e in records if e['event']=='intake'] == [1,2]
        assert model.valuation.history == dict(U=[], I=[])
    finally:
        model.End()


@pytest.mark.parametrize('mode', ['shadow', 'blend'])
def test_packed_training(tmp_path, monkeypatch, mode):
    from test_decoupled_school import xml_dataset
    from test_compiled_word_chunk import _tiny_canonical_model
    import xml.etree.ElementTree as ET
    import json
    path = tmp_path/'train.xml'
    data = xml_dataset(path, [('a','b')])
    root = ET.parse(path)
    first, second = root.findall('.//turn')
    first.remove(first.find("target"))
    second.set('valence','1')
    root.write(path)
    data.loadXML(path)
    model = _tiny_canonical_model(tmp_path, monkeypatch, batch_size=1, data=data,
        architecture_overrides={'attentionBudget': 20, 'fourCortices': True, 'perceptDelay': True},
        training_overrides={'sentencesPerBrick': 2})
    try:
        trace = tmp_path/'trace'
        model.valuation = Ledger(mode, trace=trace)
        model.valuation.history['U'] = [-1., 1.]*32
        model.runEpoch(optimizer=model.getOptimizer(), batchSize=1, max_batches=1)
        events = [json.loads(line) for line in trace.read_text().splitlines()]
        assert [e['w'] for e in events if e['event']=='intake'] == [1,2]
        u, = [e for e in events if e['event']=='U']
        assert u['assigned'] == -.5 and u['unassigned'] == 0.
        assert len(model.valuation.history['U']) == 65
        assert not model.valuation.targets
    finally:
        model.End()


def test_automatic_without_store(tmp_path, monkeypatch):
    from test_item18_expect import lesson
    from test_item14_tree_operators import supplied
    from Assessment import stage_operators
    import json
    menu = stage_operators('s1_store_recall', 'automatic')
    assert 'store' not in menu and 'recall' in menu
    model = lesson(tmp_path, monkeypatch, ' '.join(menu),
                   {'attentionBudget':10, 'fourCortices':True, 'sceneShape':'32 32 1'})
    try:
        trace = tmp_path/'trace'
        model.valuation = Ledger(storage='automatic', trace=trace)
        model.eval()
        a = dict(text='', scene=[[2,7,0,224]], valence=1.)
        with monkeypatch.context() as patch, torch.no_grad():
            supplied(model, patch, ['activate','recall']*6)
            model.conversation([a,a])
        records = [json.loads(line) for line in trace.read_text().splitlines()]
        memory = [(e['w'],*e['memory']) for e in records if e['event']=='action']
        assert sum(w==1 and code==1 for w,code,src in memory)==1
        assert not any(w==1 and src>0 for w,code,src in memory)
        assert any(w==2 and src==1 for w,code,src in memory)
        assert model.valuation.bank is None
    finally:
        model.End()


def test_bank_capacity_content_and_isolation():
    from Valuation import open_bank, exchange, advance_bank
    a, b = torch.eye(2), torch.eye(2).flip(0)
    yes = torch.ones(2, dtype=torch.bool)
    no = ~yes
    bank = open_bank(None,a,2)
    def step(bank, p, request, surprise):
        return exchange(bank,p,torch.tensor([1.,-1.]),request,surprise,yes,yes,2)
    bank, _, hit, _, code, src, evicted = step(bank, a, yes, yes)
    assert not hit.any() and code.tolist()==[1,1]
    bank, _, hit, _, code, src, evicted = step(bank, b, yes, yes)
    assert not hit.any() and code.tolist()==[0,0]
    bank = advance_bank(bank, yes, None, active=yes)
    bank = advance_bank(step(bank,b,no,yes)[0],yes,None,active=yes)
    bank, read, hit, poles, code, src, evicted = step(bank, a, yes, yes)
    assert hit.all() and torch.equal(read,a) and src.tolist()==[1,1]
    assert poles.tolist()==[1.,-1.] and code.tolist()==[-4,-4]
    bank = advance_bank(bank, yes, torch.tensor([False,True]),active=yes)
    assert step(bank,a,yes,no)[-2].tolist()==[2,-1]
    assert step(open_bank(None,a,1),a,yes,no)[-2].tolist()==[-1,-1]


def test_training_trace_is_read_only(tmp_path, monkeypatch):
    from test_decoupled_school import xml_dataset
    from test_compiled_word_chunk import _tiny_canonical_model
    from ViterbiCredit import OnlineCredit
    actions = []
    original = OnlineCredit.record
    def watch(self, turn, features, action, *args, **kwargs):
        actions.append(action.tolist())
        return original(self, turn, features, action, *args, **kwargs)
    monkeypatch.setattr(OnlineCredit, 'record', watch)

    def train(mode):
        data = xml_dataset(tmp_path/'sample.xml', [('x',)])
        model = _tiny_canonical_model(tmp_path, monkeypatch, batch_size=1, data=data,
            architecture_overrides={'attentionBudget': 10,'fourCortices':True})
        try:
            model.valuation = Ledger(mode)
            actions.clear()
            model.runEpoch(optimizer=model.getOptimizer(), batchSize=1, max_batches=1)
            return list(actions), torch.random.get_rng_state(), {
                k: t.detach().clone() for k,t in model.named_parameters()}
        finally:
            model.End()

    with torch.random.fork_rng():
        base, rng, weights = train('baseline')
    traced, after, current = train('shadow')
    assert base and base == traced
    assert torch.equal(after, rng)
    assert weights.keys() == current.keys()
    assert not [k for k in weights if not torch.equal(current[k],weights[k])]


def test_prequential_scoring_and_replay():
    import json
    from Valuation import forecast
    book = Ledger('it')
    events = []
    book.emit = events.append
    book.history['I'] = [-1.,1.]*32
    x = torch.ones(2)
    def row(b,key,target):
        return b,'a',None,target,key,0,x,True,{}
    for i in range(16):
        book.tick([row(0,1,'Ash'),row(1,2,'')],True)
    assert not book.targets
    book.tick([row(0,1,'Ash'),row(1,1,'')],True)
    good, bad = [e for e in events if e['event']=='I']
    assert good['raw'] < 0 < bad['raw']
    assert good['mean']==bad['mean']==0
    assert all(math.isclose(e['assigned']+e['unassigned'],e['net']) for e in (good,bad))
    assert not forecast(book.tables['answer'], [1],json.dumps([0,'Ashx']))
    assert not forecast(book.tables['answer'], [1],json.dumps([1,'Ash']))
    snapshot = list(book.history['I'])
    book.tick([row(0,2,'Ash')],False)
    assert book.history['I']==snapshot
    book.replaying=True
    book.consume((torch.ones(1,1,16),None), True, ())
    assert book.history['I']==snapshot


@pytest.mark.parametrize('packed', [False, True])
def test_graph_delays(tmp_path, monkeypatch, packed):
    """Inspect the actual Order 0 columns and the previous mental state."""
    from test_decoupled_school import xml_dataset
    from test_compiled_word_chunk import _tiny_canonical_model
    import xml.etree.ElementTree as ET
    import GraphPump
    path = tmp_path/'turns.xml'
    data = xml_dataset(path, [('a','b')])
    root = ET.parse(path)
    first, second = root.findall('.//turn')
    first.remove(first.find('target'))
    root.write(path)
    data.loadXML(path)
    model = _tiny_canonical_model(tmp_path, monkeypatch, batch_size=1, data=data,
        language_overrides={'rulesAvailable':'look done act activate'},
        architecture_overrides={'attentionBudget':20,'fourCortices':True,'perceptDelay':True,'dualClock':True},
        training_overrides={'sentencesPerBrick':2})
    try:
        assert model.dual_clock
        assert not {'store', 'recall'}.intersection(model.attention.control.enabled_tree_operators())
        owner = model._concept_owner()
        inputs, mental, next_state = [], [], []
        original = owner.delayed_percepts
        def observe(values, rows, **kwargs):
            result, columns = original(values,rows,**kwargs)
            if kwargs.get('sensed') is not None:
                prior = result[len(values):,0,0].detach()
                snapshot = prior.new_zeros(owner.basic_percepts.capacity,2)
                snapshot.index_copy_(0,columns[len(values):]-len(snapshot),prior)
                inputs.append(snapshot)
            return result, columns
        monkeypatch.setattr(owner,'delayed_percepts',observe)
        upward, shift = GraphPump.cognize, GraphPump.advance
        def read(model,tick):
            mental.append(tick.previous.clone())
            return upward(model,tick)
        def advance(*args):
            result = shift(*args)
            next_state.append(result[0].observed.transpose(0,1).clone())
            return result
        monkeypatch.setattr(GraphPump,'cognize',read)
        monkeypatch.setattr(GraphPump,'advance',advance)
        if packed:
            model.runEpoch(optimizer=model.getOptimizer(), batchSize=1, max_batches=1)
        else:
            model.eval()
            model.conversation([dict(text='a'),dict(text='b')])
        assert len(inputs)==len(mental)==len(next_state)
        split = next(i for i,row in enumerate(inputs) if row.any())
        assert split and len(inputs)>split+1
        assert all(torch.equal(row,inputs[split]) for row in inputs[split:])
        assert all(torch.equal(mental[i],next_state[i-1]) for i in range(1,len(inputs)) if i!=split)
    finally:
        model.End()


def test_two_clock_residency():
    from Valuation import open_bank, exchange, advance_bank
    a, b = torch.eye(2), torch.eye(2).flip(0)
    yes = torch.ones(2, dtype=torch.bool)
    no = ~yes
    def step(bank, p, read, write):
        return exchange(bank,p,torch.tensor([1.,-1.]),read,write,yes,yes,1)
    bank = open_bank(None,a,2)
    for p in [a,b]:
        bank = advance_bank(step(bank,p,no,yes)[0],yes,None,active=yes)
    bank, _, _, _, _, source, evicted = step(bank,b,yes,no)
    assert source.tolist()==[2,2] and not evicted.any()
    bank, read, hit, _, _, source, evicted = step(bank,a,yes,no)
    assert hit.all() and torch.equal(read,a)
    assert source.tolist()==[1,1] and evicted.tolist()==[2,2]
    assert bank[3].sum(1).tolist()==[1,1]


def test_world_delay_resets_and_stationarity():
    from Articulation import WorldDelay
    prior = torch.zeros(2,3,6,2)
    prior[0,1,3,0] = 1
    prior[1,1,2,0] = 1
    prior[0,2,5,0] = 1
    view = WorldDelay.freeze(prior)
    prior.zero_()
    a = view.at(torch.tensor([1,1]))
    for i in range(11):
        rows, v = view.at(torch.tensor([1,2]))
        assert torch.equal(v[:,0],a[1][:,0])
        assert not v[:,1].any()
    rows, v = view.at(torch.tensor([2,2]))
    assert rows[v[:,0,0].bool()].tolist() == [5]


def test_checkpoint_keeps_pending_credit_only_on_resume(tmp_path, monkeypatch):
    from test_item18_expect import lesson
    from Valuation import open_bank
    with monkeypatch.context() as setup:
        model = lesson(tmp_path, setup, 'look done act activate recall',
                   {'attentionBudget': 10, 'fourCortices':True,'perceptDelay':True,
                    'storagePolicy':'automatic','valuationMode':'blend','dualClock':True})
    try:
        path = tmp_path/'pending.ckpt'
        book = model.valuation
        book.history['U'] = [-1.,1.]*32
        book.tick([(0,'a',None,None,1,2,torch.ones(2),True,{})],True)
        book.bank = open_bank(None,torch.eye(2),3)
        book.bank[2][0,0] = 1
        model.save_weights(path)
        book.reset([True])
        assert model.load_weights(path,require_match=True,resume_training=True)
        assert book.bank[2][0,0]==1
        book.tick([(0,'b',-1.,None,1,1,torch.ones(2),True,{})],True)
        assert book.targets[0][0]==2 and book.targets[0][-1]==-.5
        assert model.load_weights(path,require_match=True,resume_training=False)
        assert not book.lanes and book.bank is None and len(book.history['U'])==64
        assert not book.targets
    finally:
        model.End()


@pytest.mark.parametrize('mode', ['paired', 'compact'])
def test_completed_sentence_available_only_on_voluntary_hit(tmp_path, monkeypatch, mode):
    monkeypatch.setenv('BASICMODEL_STM', mode)
    from test_item18_expect import lesson
    from test_item14_tree_operators import supplied
    import GraphPump
    model = lesson(tmp_path, monkeypatch,'look done act activate recall',
                   {'attentionBudget':10,'fourCortices':True,'sceneShape':'32 32 1',
                    'dualClock':True,'perceptDelay':True,'storagePolicy':'automatic'})
    original = GraphPump.concentrate
    hits, closing = [], []
    def inspect(*args, **kwargs):
        result = original(*args, **kwargs)
        prior = kwargs.get('completed_sentence')
        if prior is not None and prior[0].any():
            if mode == 'compact':
                assert prior[1] is None
                hits.append((args[1].forest.read(args[1].forest.previous().long().argmax(1))[0],
                             result.inputs.state.points_at()[:, 0]))
            else:
                hits.append((prior[1].clone(),result.inputs.current.clone()))
        return result
    monkeypatch.setattr(GraphPump,'concentrate',inspect)
    observe = model.valuation.consume
    def consume(*args,**kwargs):
        if mode == 'compact':
            assert len(model.valuation.bank) == 5
            closing.append(model.valuation.forest.read(0)[0].clone())
        else:
            closing.append(model.valuation.bank[5].clone())
        return observe(*args,**kwargs)
    monkeypatch.setattr(model.valuation,'consume',consume)
    try:
        model.eval()
        a = dict(text='', scene=[[2,7,0,224]], valence=1.)
        with torch.no_grad():
            supplied(model,monkeypatch,['activate','recall']*6)
            model.conversation([a,dict(a,valence=0.)])
        assert len(closing)==2 and closing[0].any()
        assert len(hits)==1
        prior, restored = hits[0]
        assert torch.equal(prior,closing[0]) and torch.equal(restored,prior)
        assert model.valuation.bank is None
    finally:
        model.End()


def test_previous_sentence_is_a_blind_diagnostic(tmp_path):
    from collections import defaultdict, Counter
    from Assessment import emit_stage_xml, stage_operators
    from AgeChart import chart
    stage = 'previous_sentence'
    assert stage not in {name for _,name,_ in chart()}
    assert stage_operators(stage) == stage_operators('one word')
    assert not {'store','recall'}.intersection(stage_operators(stage))
    paths = emit_stage_xml(stage,tmp_path,count=48)
    trials = []
    for path in paths.values():
        mapping = defaultdict(Counter)
        sequences = set()
        for a,b,c in read_conversations(path):
            assert 'target' not in a
            assert b['target']==a['text'] and c['target']==b['text']
            assert len(set(t['text'] for t in (a,b,c)))==3
            for item in (b,c):
                mapping[item['text']][item['target']] += 1
            sequences.add(tuple(t['text'] for t in (a,b,c)))
        assert len(sequences)==48 and all(len(v)==6 for v in mapping.values())
        assert all(set(v.values())=={2} for v in mapping.values())
        trials.append(sequences)
    assert trials[0].isdisjoint(trials[1])


def test_finished_lane_waits_for_other_thoughts():
    from Valuation import open_bank, advance_bank
    symbols = torch.ones(2,4,2)
    bank = open_bank(None,torch.eye(2),4,symbols)
    active = torch.ones(2,dtype=torch.bool)
    closed = torch.tensor([True,False])
    bank = advance_bank(bank, closed, None, symbols, active=active)
    for i in range(10):
        bank = advance_bank(bank,closed,None,2*symbols,active=~closed)
    bank = advance_bank(bank,active,None,3*symbols,active=~closed)
    assert bank[4].tolist()==[1,1]
    assert torch.equal(bank[5][0],symbols[0])
    assert torch.equal(bank[5][1],3*symbols[1])
