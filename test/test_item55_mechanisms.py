"""§12 mechanism certificates. No learned grammar or identity gate is claimed."""
from Memory import Ideas
from dataclasses import fields
import gc
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from nomination_fixtures import recurrent_word

ROOT = Path(__file__).resolve().parents[1]
CLOCKS = (0, 25, 50, 100, 200, 400, 777, 1500, 3000)


def _serial_read(tmp_path, clock=0, offset=0):
    # Collect the preceding completed read before allocating another model.
    gc.collect()
    from test_ltm_consolidation import _make_model, _SERIAL_CONFIG
    from reading_fixtures import capture_readings
    from What import What
    # Same serial fixture, ordinary chooser. The older provisioning helper's
    # controlled chooser is installed only for its original pathname.
    config = tmp_path / 'serial.xml'
    config.write_text(Path(_SERIAL_CONFIG).read_text())
    torch.manual_seed(20261010)
    model = _make_model(str(config))
    model.when_time.fill_(clock)
    model._tensor_peer_while_eager = True
    model.environment.checkpoint_every_batches = 0
    store = model.symbolSpace.ltm_store
    initial_rows, initial_clock = len(store), int(store.names_issued)
    omission_rows, forecast_rows = [], []
    import ThoughtStream
    patches = pytest.MonkeyPatch()
    native_write = ThoughtStream.write
    def thought_write(host, meaning, **options):
        start=len(model.symbolSpace.ltm_store)  # the store in use
        result=native_write(host,meaning,**options)
        if '_omitted_symbol' in dict(meaning.bindings):
            omission_rows.extend(range(start,len(model.symbolSpace.ltm_store)))
        return result
    def observe(write, target):
        def append(value, **options):
            start=len(target)
            result=write(value,**options)
            if options.get('surprise',-1.) >= 0:
                forecast_rows.extend(range(start,len(target)))
            return result
        return append
    patches.setattr(ThoughtStream,'write',thought_write)
    from reading_fixtures import wrap_ltm_method
    wrap_ltm_method(store,'append_meaning',observe,patches)
    # The loop forces no push: the reading is supplied here, each push and
    # the first offered rule, so that the certificate has a kept reading.
    from reading_fixtures import take_offered_rules
    take_offered_rules(model, patches)
    try:
        programs = []
        for text in ('cat sat','cat ran'):
            raw = model.inputSpace.prepInput([' '*offset+text])
            with capture_readings(model) as captured, torch.no_grad():
                model.runBatch(train=False, split='validation', batchSize=1,
                    batch_override=(raw, torch.empty(1,0)), document_keys=('item55',),
                    questions=(What.present(0,split='validation'),))
            programs.extend(p for batch in captured.values() for p in batch if p is not None)
        assert programs, 'certificate needs a kept native reading'
        store = model.symbolSpace.ltm_store
        assert len(store), 'certificate needs durable rows'
        # The answer's public tensor is the completed conceptual value.
        answer = model._last_what_actual[0].what
        assert torch.is_tensor(answer), 'certificate needs an actual model answer'
        addresses = {store.row_name(i):i for i in range(len(store))}
        referents = store.referent.clone()
        from Memory import OCCURRENCE
        for i in range(len(store)):
            if int(referents[i,0]) == OCCURRENCE:
                referents[i,1] = addresses[int(referents[i,1])]
        return dict(programs=[p.actions.detach().clone() for p in programs],
            rows={k.removeprefix('addressing.'):v.detach().clone() for k,v in store.state_dict().items()},
            forecast_errors=tuple(forecast_rows),
            time_start=store.when_start,
            omissions=tuple(omission_rows), forecasts=tuple(omission_rows),
            semantics=referents,
            initial_rows=initial_rows, initial_clock=initial_clock, count=len(store),
            content=store.slots[:len(store)].detach().clone(), answer=answer.detach().clone())
    finally:
        patches.undo()
        model.End()
        model.symbolSpace.soft_reset()
        from Layers import GrammarLayer
        GrammarLayer.set_chart_authority(None)


def _stream_code_banks(tmp_path,monkeypatch):
    """Both streams read the same online word context and preserve their bank axes."""
    from identity_experiment import make_model
    from CaseSelection import stage_case_bank,select_cases,fold_cases,search_cases
    from Meaning import ConceptualMeaning
    torch.manual_seed(20261010)
    model=make_model(tmp_path,monkeypatch)
    from reading_fixtures import read_in_source_order
    read_in_source_order(model, monkeypatch)
    try:
        with torch.no_grad():
            owner=model._concept_owner();book=owner.similarity_codebook
            # Admit the form this placement certificate observes. A free
            # sentence may instead bind it to an accessible cover, whose
            # native identity cache deliberately does not vary by stream.
            word=recurrent_word(owner.interpret, (), (), form='cat')
            # A word with no object stands for itself.
            assert owner.interpret.forward(word) is None
            cid=word
            row=owner._concept_row_of(cid)
            point=book.lookup_rows(torch.tensor(row))
            meaning=ConceptualMeaning(torch.stack((point,point*0,point*0)),
                torch.tensor([True,False,False]),role_refs=(('sym',cid),None,None))
            # The certificate supplies two distinct situated observations.
            # Bare objectless readings need not have closed point-valued rows.
            from dataclasses import replace
            from ClauseRow import Clause
            for stream, value in enumerate((replace(meaning,roles=meaning.roles*.5),meaning)):
                model.symbolSpace.ltm_store.write_clause(
                    Clause(value, point=value.roles[0], refs=(cid,-1,-1), order=0),
                     )
            # Placement now consumes the kept reading online, not stored
            # memberships. One word seat accumulates contexts across streams.
            for form in ('context-a', 'context-b'):
                other=recurrent_word(owner.interpret, (), (), form=form)
                other_row=owner._concept_row_of(other)
                owner._sentence_seen_rows[0].fill_(-1)
                owner._sentence_seen_rows[0, :2] = torch.tensor([row,other_row])
                owner.prime_seen(torch.tensor([[row,other_row]]))
                owner._observed_knowing.zero_()
                owner._observed_knowing[0,[row,other_row],0] = 1.
                book.mereology.observe_close(SimpleNamespace(
                    word_rows=torch.tensor([row,other_row]), concept_ids=torch.tensor([cid,other])))
            assert int(book.mereology.placement_witnesses[row]) == 2
            assert bool(book.mereology.placement[row].ne(0).any())
            book.mereology.begin_forward()
            leaves=book.lookup_rows(torch.tensor([[row],[row]]),streams=True)
            torch.testing.assert_close(leaves[0],leaves[1],rtol=0,atol=0)
            bank=stage_case_bank(owner,torch.tensor([[cid],[cid]]),limit=16)
            position=(bank.ids==cid).nonzero().item()
            assert torch.equal(bank.codes[:,position],leaves[:,0])
            assert torch.equal(model._grammar_target_word('cat',stream=1),leaves[1,0])
            # Both the batched fold and its free inverse use their own codes.
            from test_compound_cases import _bank
            fixture=_bank()
            codes=torch.stack((fixture.codes,fixture.codes*3))
            fixture=fixture._replace(codes=codes,
                eligible=torch.tensor([[True,False,False,True,False],[True,False,False,True,False]]))
            parent=fold_cases(select_cases(fixture,torch.tensor([40,40]),torch.tensor([10,10])))
            assert torch.equal(parent[1],parent[0]*3)
            left,right,valid=search_cases(fixture,parent)
            assert valid.all()
            assert torch.equal(left,codes[:,3]) and torch.equal(right,codes[:,0])
    finally:
        model.End()
        model.symbolSpace.soft_reset()


@pytest.mark.usefixtures('eager_reading')
def test_clock_independence(tmp_path, eager_reading):
    baseline = None
    measurements = []
    for clock in CLOCKS:
        value = _serial_read(tmp_path, clock=clock)
        # Entering chunks now carry current time (§1.6). The existing predictor
        # and answer reader see that band; their numeric forecasts are allowed
        # to vary. Keep their values in the certificate, not in content equality.
        measurements.append(dict(clock=clock,answer=value['answer'].tolist(),
            omission_rows=value['omissions'],
            omission_trust=value['rows']['trust'][list(value['omissions'])].tolist(),
            forecast_content=value['rows']['slots'][list(value['forecasts'])].tolist(),
            activity=value['rows']['activity'].tolist()))
        assert torch.isfinite(value['answer']).all()
        # Reading pending identities can close into a Part row. The store
        # writes no time over a row: a row holds what its percepts' times
        # composed to, which is no single tick to decode. Each row has a
        # name of its own.
        start = value['time_start']
        timed = value['rows']['slots'][value['initial_rows']:value['count'],start:start+4].ne(0).any(-1)
        names =value['rows']['row_names'][:value['count']]
        assert names.unique().numel() == names.numel()
        assert int(value['rows']['names_issued']) >= int(names.max())
        if baseline is None:
            baseline = value
            continue
        assert len(value['programs']) == len(baseline['programs'])
        for a,b in zip(value['programs'],baseline['programs']):
            torch.testing.assert_close(a,b,rtol=0,atol=0)
        assert value['rows'].keys() == baseline['rows'].keys()
        assert (value['initial_rows'],value['count']) == (baseline['initial_rows'],baseline['count'])
        # Located content has different native hashes when its time changes;
        # compare the retained references by the same physical-row isomorphism.
        torch.testing.assert_close(value['semantics'],baseline['semantics'],rtol=0,atol=0)
        assert value['omissions'] == baseline['omissions']
        for name in value['rows']:
            if name == 'names_issued':
                continue  # Verified against the row names above.
            if name == 'referent':
                continue  # Typed references are compared by seat isomorphism above.
            if name in ('activity','trust'):
                first,second = value['rows'][name].clone(),baseline['rows'][name].clone()
                assert torch.isfinite(first).all()
                rows = list(value['forecast_errors'] if name == 'activity' else value['omissions'])
                if name == 'activity':
                    assert rows == list(baseline['forecast_errors'])
                    assert first[rows].le(1).all() and first[rows].ge(0).all()
                else:
                    assert first[rows].le(0).all() and first[rows].ge(-1).all()
                first[rows] = second[rows] = 0
                torch.testing.assert_close(first,second,rtol=0,atol=0,msg=name)
                continue
            if name == 'slots':
                before, after = value['initial_rows'], value['count']
                torch.testing.assert_close(value['rows'][name][:before],baseline['rows'][name][:before],rtol=0,atol=0)
                torch.testing.assert_close(value['rows'][name][after:],baseline['rows'][name][after:],rtol=0,atol=0)
                earlier = baseline['rows'][name][before:after,start:start+4]
                # The same rows hold a time at every clock.
                assert torch.equal(timed,earlier.ne(0).any(-1))
                first, second = value['rows'][name].clone(), baseline['rows'][name].clone()
                first[before:after,start:start+4] = second[before:after,start:start+4] = 0
                first[list(value['forecasts'])] = second[list(baseline['forecasts'])] = 0
                torch.testing.assert_close(first,second,rtol=0,atol=0)
                continue
            torch.testing.assert_close(value['rows'][name],baseline['rows'][name],rtol=0,atol=0,msg=name)
    import json
    (tmp_path/'certificate.json').write_text(json.dumps(dict(
        exact_content_and_programs=True, time_sensitive_reads=measurements,
        differing_binding_row=None, clock_dependent_binding=False),indent=2))


@pytest.mark.usefixtures('eager_reading')
def test_offset_independence(tmp_path):
    first, second = (_serial_read(tmp_path,offset=offset) for offset in (0,7))
    same = (len(first['programs']) == len(second['programs'])
            and all(torch.equal(a,b) for a,b in zip(first['programs'],second['programs']))
            and torch.equal(first['content'],second['content']))
    # §12 explicitly requires recording this finding, without chooser tuning.
    if not same:
        pytest.xfail('§12 offset finding: absolute .where changes the kept program or row content')


def test_stream_code_banks_keep_their_independent_batch_axes(tmp_path,monkeypatch):
    _stream_code_banks(tmp_path,monkeypatch)


def test_interleaving(tmp_path,monkeypatch,eager_reading):
    from test_interleave_schedule import test_one_native_read_retains_shared_owner
    test_one_native_read_retains_shared_owner(tmp_path,monkeypatch,False,eager_reading)


def test_preposition_idempotence(monkeypatch):
    from Language import PrepositionLayer
    op = PrepositionLayer(4,4)
    marker = torch.tensor([.2,.3,.4,.5])
    for phrase in (torch.tensor([.1,.4,.6,.2]),torch.arange(12.).reshape(3,4)):
        once = op.compose(marker.expand_as(phrase),phrase)
        assert torch.equal(op.compose(marker.expand_as(phrase),once),once)
        leaf, back = op.reverse(once,marker=marker.expand_as(phrase))
        assert torch.equal(leaf,marker.expand_as(phrase)) and torch.equal(back,phrase)
    from test_clause_acceptance import SentenceFixture
    from chunk_fixtures import declare_compose
    from reading_fixtures import application
    fixture=SentenceFixture(monkeypatch)
    # Idempotence is the retired preposition rule's own behaviour; this
    # test declares that rule.
    declare_compose(fixture, 'preposition')
    for phrase in (('surface','a','cat'),application('chased',('surface','a','cat'))):
        once=('preposition','in',phrase)
        first=fixture.clause(once)
        second=fixture.clause(('preposition','in',once))
        torch.testing.assert_close(first.meaning.roles,second.meaning.roles,rtol=0,atol=0)
        assert first.meaning.metadata()==second.meaning.metadata()
        assert first.refs==second.refs
        torch.testing.assert_close(first.point,second.point,rtol=0,atol=0)


@pytest.mark.usefixtures('eager_reading')
@pytest.mark.usefixtures('taught_models')
def test_surface_inverses(tmp_path, monkeypatch):
    from Language import (SurfaceLayer, LowerLayer, PrepositionLayer, MarkerUnaryLayer,
        LowerUnaryLayer, DefiniteUnaryLayer, PrepositionUnaryLayer, SurfaceUnaryLayer,
        SwapLayer, OperationSelectionLayer, _BinaryGrammarOpAdapter)
    left,right = torch.rand(2,8),torch.rand(2,8)
    surface = SurfaceLayer(8,8)
    parent = surface.compose(left,right)
    for side,witness in (('left',left),('right',right)):
        a,b = surface.reconstruct(parent,witness,side)
        torch.testing.assert_close(a,left)
        torch.testing.assert_close(b,right)
    compiled = torch.compile(surface.generate, backend='eager', fullgraph=True)
    a,b = compiled(parent)
    torch.testing.assert_close(surface.compose(a,b),parent,atol=1e-5,rtol=1e-5)
    for face,base in ((LowerUnaryLayer,LowerLayer(8,8)),
                      (DefiniteUnaryLayer,LowerLayer(8,8)),
                      (PrepositionUnaryLayer,PrepositionLayer(8,8)),
                      (SurfaceUnaryLayer,surface)):
        unary = face(base)
        if isinstance(base,SurfaceLayer):
            with torch.no_grad(): unary.marker.fill_(.125)
        else:
            assert not list(unary.parameters())
            assert torch.equal(unary.marker, torch.zeros_like(unary.marker))
        assert unary.base is base
        value = unary.compose(right)
        restored = unary.reverse(value)
        assert torch.is_tensor(restored) and restored.shape == right.shape
        torch.testing.assert_close(restored,right)
        if not isinstance(base,SurfaceLayer):
            a,b = base.reverse(base.compose(left,right),marker=left)
            assert torch.equal(a,left) and torch.equal(b,right)
    transpose = SwapLayer()
    a,b = transpose.reverse(*transpose.compose(left,right))
    assert torch.equal(a,left) and torch.equal(b,right)
    layer = OperationSelectionLayer(d_model=8,ops=[_BinaryGrammarOpAdapter(transpose)])
    def binary(x,candidates,*args,**kwargs):
        return x.new_zeros((*x.shape[:2],1)), x.new_full(candidates.shape[:-1],100.)
    monkeypatch.setattr(layer.chooser,'score_binary',binary)
    slab = torch.stack((left,right),1)
    # Swap needs a node a binary rule made (the unreduced tree): given here.
    _,value,route = layer(slab,slots=2,allowance=3,rounds_left=3,swap_ready=torch.ones(2,dtype=torch.bool))
    assert route['kind'].tolist() == [3,3] and route['depth'].tolist() == [2,2]
    assert torch.equal(value,slab.flip(1))
    _,_,again = layer(value,slots=2,allowance=3,rounds_left=3,previous_unary=route['previous_unary'],
                      swap_ready=torch.ones(2,dtype=torch.bool))
    assert again['kind'].tolist() == [0,0]
    from GrammarLessons import ComposeLessonStates
    lesson = ComposeLessonStates()
    lesson.record(3,slab[:1],dict(load_depth=torch.tensor([2])),
        dict(valid=torch.tensor([True]),kind=torch.tensor([3]),op=torch.tensor([0]),position=torch.tensor([0]),probabilities=torch.ones(1,1)))
    lesson.record(4,slab[:1].flip(1),dict(load_depth=torch.tensor([2])),
        dict(valid=torch.tensor([True]),kind=torch.tensor([0]),op=torch.tensor([0]),position=torch.tensor([0]),probabilities=torch.ones(1,1)))
    attempted = torch.zeros(1,6,dtype=torch.bool);attempted[:,3:5]=True
    states = lesson.sentence(0,torch.tensor([0,1]),attempted=attempted)
    assert states[0]['spans'] == ((0,),(1,)) and states[1]['spans'] == ((1,),(0,))
    from Spaces import ConceptualSpace, LanguageOperationChoice
    columns = tuple(torch.arange(4).reshape(2,2)+10*i for i in range(4))
    from chunk_fixtures import from_stack
    from Memory import STMChunks as chunks
    state=from_stack(slab,torch.tensor([2,2]),*columns)
    # Swap exchanges the two sides of a node a binary rule made, never a
    # value or an age: the rule's node first, then the swap, twice.
    applied,none = torch.ones(2,dtype=torch.bool),torch.zeros(2,dtype=torch.long)
    made=ConceptualSpace.apply_language_choice(state,
        LanguageOperationChoice(parent,torch.ones(2,dtype=torch.long),none,none,applied,torch.ones(2),none,applied))
    node,streams = chunks.swap_node(made,parent),torch.arange(2)
    assert (node >= 0).all()
    choice=LanguageOperationChoice(parent,route['kind'],none,route['op'],applied,route['probability'],route['action'],applied)
    swapped=ConceptualSpace.apply_language_choice(made,choice)
    for field,(a,b) in enumerate(zip(swapped,made)):
        if field == chunks.CHILDREN:
            assert torch.equal(a[streams,node],b[streams,node].flip(-1))
            others = torch.ones(a.shape[1],dtype=torch.bool);others[node[0]] = False
            assert bool((node == node[0]).all()) and torch.equal(a[:,others],b[:,others])
        else:
            assert torch.equal(a,b)
    restored = ConceptualSpace.apply_language_choice(swapped,choice)
    for a,b in zip(restored,made):
        assert torch.equal(a,b)
    _native_step_comparison(tmp_path, monkeypatch)


def _native_step_comparison(tmp_path, monkeypatch):
    """Two real walks differ by one controlled, content-preserving step.

    The fixture controls the route, not the cost or comparison. The paired
    walks are two streams of one batch reading the same sentence, so the
    additional step is independently auditable. The route is supplied at the
    loop's chooser, where the single loop takes its rules; the grammar runs
    the rule the round took.
    """
    from test_compiled_word_chunk import _tiny_canonical_model
    from ReferenceContext import reference_requests
    from reading_fixtures import use_eager_reading
    for extra in ('swap','question'):
        with monkeypatch.context() as patch:
            use_eager_reading(patch)
            paired=extra!='question'
            batch=2 if paired else 3
            model = _tiny_canonical_model(tmp_path, patch, input_width=32,
                word_buckets='8', batch_size=batch, stm_capacity=8, concept_rows=64,
                architecture_overrides={'omissionTarget': 1},
                training_overrides={ 'reconstructionPlacement':'eager'})
            model._tensor_peer_while_eager = True
            # Each row's units, the delimiters between the words too, are
            # pushed as leaves: the words in their order, then the
            # delimiters in theirs.
            from reading_fixtures import UnitOrder
            class WordsThenDelimiters(UnitOrder):
                def positions(self, forms, spans):
                    return [row[0::2] + row[1::2] for row in super().positions(forms, spans)]
            patch.setattr(model, '_attention_supplied_reading', WordsThenDelimiters(), raising=False)
            model.inputSpace.data.has_supervised_outputs = False
            language = model.languageSpace
            operation = language.language_layer.operation_layer
            if not paired:
                surface=next(op.gl for op in operation.ops if op.gl.rule_name=='surface')
                with torch.no_grad():surface.marker_map.weight.mul_(2.)
            # The route is the loop's: each unit's push at the round after
            # it is attended to, then the rules named for the row, one a
            # round. Swap exchanges the sides of a node a binary rule made,
            # so it follows one.
            if paired:
                # Five leaves are held at the close: four nodes make the tree.
                closes = (('add',) * 4, ('add', extra, 'add', 'add', 'add'))
                route = lambda b: ({}, closes[b])
                # A training close writes no sentence by itself (9c9ec6de75,
                # acd1b77703): each walk's tree is stored by remember(),
                # taken by both streams after their rules, before done.
                language.make_available('remember')
            else:
                # The first two words make a node as the second arrives; the
                # third word and the two delimiters are held beside it at
                # the close, and surface, whose inverse needs no marker,
                # makes every node.
                after = (('surface', 'swap'), ('surface',), ('surface',))
                route = lambda b: ({2: after[b]}, ('surface',) * 3)
            from reading_fixtures import pushing, push_action
            chooser = model._stm_reducer()
            choose_look = chooser.choose_look
            names = list(operation.op_names) + list(operation.unary_names)
            assert len(operation.op_names) == chooser.r_reduce
            from Language import LanguageSpace
            remember = LanguageSpace.TREE_OPERATORS.index('remember')
            walk, observed = {}, []
            def round_choice(key, can_look, **options):
                rules = options.get('rules')
                if rules is None:
                    return choose_look(key, can_look, **options)
                if not walk or walk.get('closed'):
                    walk.update(closed=False, pushed=[0] * batch, remembered=[False] * batch,
                                queue=[[] for _ in range(batch)], closing=[False] * batch)
                looks = 2 + len(chooser.fragment_kinds)
                push, pushes = pushing(chooser, options, can_look), push_action(chooser, options)
                action = torch.ones_like(can_look, dtype=torch.long)
                for b in range(batch):
                    words, close = route(b)
                    queue = walk['queue'][b]
                    if bool(push[b]):
                        walk['pushed'][b] += 1
                        queue[:] = words.get(walk['pushed'][b], ())
                        action[b] = pushes
                        continue
                    if not queue and not bool(can_look[b]) and not walk['closing'][b]:
                        walk['closing'][b] = True
                        queue[:] = close
                    if queue:
                        column = names.index(queue.pop(0))
                        assert bool(rules[b, column]), (b, names[column], walk['pushed'][b])
                        action[b] = looks + column
                    elif bool(can_look[b]):
                        action[b] = 0
                    elif paired and not walk['remembered'][b]:
                        assert bool(options['tree_open'][b, remember]), (b, 'remember')
                        walk['remembered'][b] = True
                        action[b] = pushes + 1 + remember
                walk['closed'] = all(walk['closing']) and not any(walk['queue']) and bool((action == 1).all())
                options['replay_action'] = action
                return choose_look(key, can_look, **options)
            patch.setattr(chooser, 'choose_look', round_choice)
            observe = model._sentence_observation
            def capture(*a,**k):
                result = observe(*a,**k)
                pool = model._concept_owner().mtm
                owner = model._concept_owner()
                result['reading_objects'] = {word: owner.interpret.referent(word)
                    for program in result['entries'] if program is not None
                    for word in program.word_ids.tolist() if word > 0}
                # The leaves' places in the order read are held while the
                # sentence stands: the words first here, then the delimiters.
                if 'record' in result:
                    result['leaf_positions'] = tuple(
                        model._sentence_leaf_positions(result['record'], b) for b in range(batch))
                # A test observation is taken before the kept close expires
                # STM's tree. It is never fed back into the production model.
                from dataclasses import replace
                result['observed_entries'] = tuple(
                    None if program is None else replace(program, tree=None,
                        actions=program.actions, leaves=program.leaves)
                    for program in result['entries'])
                observed.append(result)
                return result
            patch.setattr(model,'_sentence_observation',capture)
            try:
                # The taught cut divides at the space: three words and the
                # two delimiters between them. The question and the
                # declarative hold the same units, so that the swap alone
                # tells them apart.
                if not paired:
                    from nomination_fixtures import nominated_forms
                    nominated_forms(model, ('is Felix here', 'Felix is here'))
                inputs = model.inputSpace.prepInput(['alpha alpha alpha'] * 2 if paired else
                    ['is Felix here','Felix is here','is Felix here'])
                model.runBatch(train=paired, optimizer=model.getOptimizer(lr=0.) if paired else None,
                    batchSize=batch,batch_override=(inputs,torch.empty(batch,0)),
                    document_keys=('plain','stepped') if paired else ('question','declarative','control'))
                if not paired:
                    programs=observed[0]['observed_entries']
                    assert int((programs[0].actions[:,0]==3).sum())==1
                    # A concept holds its percepts' places, and the two texts
                    # put the same words in different places: the swap makes
                    # their content the same, and only that.
                    from architecture import WHERE_WIRES
                    content = model.symbolSpace.ltm_store.when_start - WHERE_WIRES
                    same = lambda i, j: torch.equal(programs[i].end_state[..., :content],
                                                    programs[j].end_state[..., :content])
                    assert same(0, 1) and not same(0, 2)
                    live=model.symbolSpace.ltm_store
                    roots = [live.location(field.row_id) for field in model._sentence_fields[0]]
                    # Their places and times distinguish the two reads; their
                    # content coordinates must still be identical.
                    torch.testing.assert_close(live.slots[roots[0],:content],live.slots[roots[1],:content],rtol=0,atol=0)
                    for program in programs:
                        reference_requests(language,program.actions,leaf_orders=program.leaf_orders)
                    from DerivationReconstruction import reconstruct
                    record=observed[0]['record']
                    placed=observed[0]['leaf_positions']
                    recovered,unavailable,defined=reconstruct(language,record,programs,lambda b:placed[b])
                    assert not unavailable.any()
                    # Surface inverses recover the word tree. Reading gives
                    # no word an object: each, with none, stands for itself.
                    expected = record.word_values.clone()
                    for b, program in enumerate(programs):
                        for position, word in zip(placed[b],program.word_ids.tolist()):
                            if word <= 0:
                                continue
                            assert observed[0]['reading_objects'][word] is None
                    torch.testing.assert_close(recovered[record.word_valid],expected[record.word_valid])
                    continue
                # The order-zero face supplies reconstruction cost directly:
                # a step carries no surcharge of its own.
                assert "reconstruction.iterations" not in model._sentence_cost_registry._terms
                programs = observed[0]['observed_entries']
                steps = [(program.actions[:, 0] > 0).sum() for program in programs]
                assert (steps[1] - steps[0]).item() == 1
                assert int((programs[1].actions[:,0] == 3).sum()) == 1
                for program in programs:
                    reference_requests(language, program.actions,leaf_orders=program.leaf_orders)
                torch.testing.assert_close(programs[0].end_state,programs[1].end_state,rtol=0,atol=0)
                assert all(walk['remembered'])
                assert len(model.symbolSpace.ltm_store)
            finally:
                model.End()


def test_absences():
    import Language
    from ClauseRow import Clause
    from Memory import LTM0
    store = Ideas(4,8, relation_capacity=8192, address_domain='stm-v1', working=True)
    assert not {'timestamp','_next_ts'} & set(store.state_dict())
    assert not any(hasattr(store,name) for name in ('timestamp','_next_ts','write_timestamp','recent','_timestamp_source'))
    assert 'eternal' not in {f.name for f in fields(Clause)}
    for name in ('_lift_when','_lower_when','TenseLayer','AspectLayer','MorphologyLayer'):
        assert not hasattr(Language,name)
    for name in ('surface_tense.py','surface_morphology.py'):
        assert not (ROOT/'bin'/name).exists()
    assert not {'tense','aspect','morphology','split','insert'} & Language.GRAMMAR_LAYER_CLASSES.keys()
    assert not {'tense','aspect','morphology'} & Language._OPERATOR_SURFACE_SCHEMAS.keys()
    import subprocess
    grammars = subprocess.check_output(['git','ls-files','data/*.grammar','test/*.grammar'],cwd=ROOT,text=True).splitlines()
    for name in grammars:
        import xml.etree.ElementTree as ET
        for rule in ET.parse(ROOT/name).iter('rule'):
            assert not any(f'{op}(' in (rule.text or '') for op in ('tense','aspect','morphology'))
