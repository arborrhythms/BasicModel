from placement_fixtures import place_types
"""Default certificates for the occupation categorizer, independent of learning gates."""
from collections import Counter
from argument_fixtures import argument_inventory, view_counts
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch
from torch import nn

from PartsOfSpeech import PartsOfSpeech, formal_arguments, flow_mask, update_flow
from Language import OperationSelectionLayer


def rule(name, arity=2, outputs=1, head=1):
    return NS(method_name=name, surface_name=name, rhs_symbols=list(range(arity)),
              lhs=','.join(f'{name}_argout{i+1}' for i in range(outputs)), head_role=head)


class Pair(nn.Module):
    def forward(self, left, right):
        return left + right


class Unary(nn.Module):
    def forward(self, value):
        return value


@pytest.fixture
def chooser():
    binary = [rule('lower', head=2), rule('intersection',head=0)]
    unary = [rule('surface_unary', 1)]
    arguments = formal_arguments(binary+unary)
    layer = OperationSelectionLayer(d_model=4, ops=[Pair(), Pair()], unary_ops=[Unary()])
    layer.configure_arguments(arguments, binary, unary)
    _, parts, _ = argument_inventory(arguments)
    return layer, parts


@pytest.mark.usefixtures('taught_models')
def test_kept_readings_alone_supply_argument_views(tmp_path, monkeypatch, eager_reading):
    from test_compiled_word_chunk import _tiny_canonical_model
    from What import What
    from AttentionLesson import prompt_need
    import GrammarLessons
    # A model that has learned no grammar: its reading's operators are named
    # (its grammar declares the markers, which are unary).
    from test_item18_expect import CANONICAL_READING
    model = _tiny_canonical_model(tmp_path, monkeypatch, batch_size=2, word_buckets='16', concept_meaning_width=8,
                                  language_overrides={'rulesAvailable': CANONICAL_READING + ' -marker'})
    from reading_fixtures import read_in_source_order
    read_in_source_order(model, monkeypatch)
    # Learned legality (item 1.2) leaves the untaught chooser free to take an
    # operator that cannot run, round after round, and never look: the
    # supplied reading names only the look and the enqueue after it.
    monkeypatch.setattr(model.languageSpace, 'learned_legality', False)
    model._tensor_peer_while_eager = True
    model.inputSpace.data.has_supervised_outputs = True
    model.inputSpace.data.train_input = ['a red cat', 'the blue dog']
    model.inputSpace.data.train_output = [torch.zeros(1),torch.zeros(1)]
    model.inputSpace.data.text_answers = {'train':['cat','dog']}
    # Rule 20: MTM nominates a form after recurrence; the words are read
    # until nominated, so that the one reading below is of known words.
    from nomination_fixtures import nominated_forms
    nominated_forms(model, ['a red cat', 'the blue dog'])
    monkeypatch.setattr(model.inputSpace.data, 'grammar_lessons', {'train': [
        dict(text='a red cat', tree=['surface',0,['add',1,2]], waits=True),
        dict(text='the blue dog', tree=['surface',0,['add',1,2]], waits=True)]}, raising=False)
    parts = model.languageSpace.parts_of_speech
    # This certificate isolates kept membership and lexical head flow.
    # Round C's independent priming certificate checks the added forecast.
    monkeypatch.setattr(parts, 'expected_arguments',
        lambda read, like: like.new_zeros(like.shape[0],len(parts.arguments)))
    events, lessons, initial = [], [], {}
    initial_views = {}
    stage = model._stage_reconstruction_teacher
    def seeded_stage():
        # Distinct, arbitrary prior classes expose an incorrect head gather.
        # This is fixture initialization, before either reading/annotation.
        if not initial:
            words = model.inputSpace._ar_word_concept_ids
            for i, word in enumerate(sorted(set(words[words>=0].flatten().tolist()))):
                parts.add(word,parts.arguments[i], parts.order_of(word))
            place_types(parts.owner)
            initial.update({int(word): parts.similarities(int(word)).clone().cpu()
                            for word in words[words>=0].unique().tolist()})
            initial_views.update(view_counts(parts))
        stage()
    monkeypatch.setattr(model,'_stage_reconstruction_teacher',seeded_stage)
    observe, lesson = parts.observe_kept, GrammarLessons.compose_loss
    from dataclasses import replace
    def snapshot(program):
        return replace(program, tree=None, actions=program.actions.clone(), leaves=program.leaves.clone())
    def observation(program, binary, unary, **kwargs):
        events.append((snapshot(program), binary, unary))
        return observe(program, binary, unary, **kwargs)
    def annotation(*args, **kwargs):
        before = view_counts(parts)
        result = lesson(*args, **kwargs)
        assert view_counts(parts) == before
        lessons.append(args[1])
        return result
    monkeypatch.setattr(parts, 'observe_kept', observation)
    monkeypatch.setattr(GrammarLessons, 'compose_loss', annotation)
    commit = model._commit_sentence
    def committed(state, sid, active, observations, wins):
        before = len(events)
        winners = [snapshot(observations[int(bool(wins[b]))]['entries'][b])
                   if bool(active[b]) else None for b in range(len(active))]
        result = commit(state,sid,active,observations,wins)
        admitted = events[before:]
        rows = active.nonzero().flatten().tolist()
        assert len(admitted)==len(rows)
        for (program,_,_), b in zip(admitted,rows,strict=True):
            winner = winners[b]
            # A later-stage winner reuses the exploit reading and therefore
            # its sole annotation; only a reading departure adds annotations.
            reading = int(bool(wins[b])) if len(lessons) > len(active) else 0
            states = lessons[reading * len(active) + b][0].student_states
            torch.testing.assert_close(program.actions,winner.actions,rtol=0,atol=0)
            torch.testing.assert_close(program.word_ids,winner.word_ids,rtol=0,atol=0)
            # Independent host replay compares every kept decision's input
            # distributions with the words its actual program carries.
            source = model.inputSpace._ar_word_concept_ids[b].tolist()
            words = winner.word_ids.tolist()
            places = sorted(source.index(word) for word in words)
            positions = {word:places.index(source.index(word)) for word in words}
            stack, trees = [], {}
            for kind, op, position in winner.actions.tolist():
                if kind == 0:
                    span = (positions[words[position]],)
                    stack.append(span); trees[span] = words[position]
                elif kind == 1:
                    rule = model.languageSpace._compose_binary_rules[op]
                    if rule.method_name == 'bind':
                        continue  # The other operand is an off-stack field.
                    right, left = stack.pop(), stack.pop()
                    span = left + right
                    trees[span] = (rule, left, right)
                    stack.append(span)
                elif kind == 3:
                    stack[-2:] = reversed(stack[-2:])
            for state in states:
                def carried(span):
                    tree = trees[span]
                    if isinstance(tree, int):
                        result = initial.get(tree, torch.zeros(len(parts.arguments))).clone()
                    else:
                        rule, left, right = tree
                        mask = flow_mask(rule)
                        # Reproduce the tree's reduction order, including its
                        # float additions, without reading chooser occupation.
                        result = (carried(left) if mask & 1 else torch.zeros(len(parts.arguments)))
                        if mask & 2:
                            result = result + carried(right)
                    for arity, op in state['operations'].get(span, ()):
                        if arity == 1 and not flow_mask(model.languageSpace._compose_unary_rules[op]):
                            result = torch.zeros_like(result)
                    return result
                for i,span in enumerate(state['spans']):
                    expected_probability = carried(span)
                    torch.testing.assert_close(state['kwargs']['occupation'][b,i].cpu(),expected_probability,rtol=0,atol=0)
        return result
    monkeypatch.setattr(model,'_commit_sentence',committed)
    with prompt_need(model,['what is red ?','what is blue ?']):
        inputs = model.inputSpace.prepInput(['a red cat', 'the blue dog'])
        model.runBatch(train=True, optimizer=model.getOptimizer(lr=.003), batchSize=2, split='train',
            batch_override=(inputs, torch.zeros(2,1)), source_rows=[[0],[1]],
            questions=(What.supervised(0,split='train',prompt='what is red ?'),
                       What.supervised(1,split='train',prompt='what is blue ?')))
    assert len(events) == 2 and len(lessons) in (2, 4)  # Later departures reuse the reading.
    expected_views = Counter(initial_views)
    for program, binary, unary in events:
        stack = []
        for kind, local, position in program.actions.tolist():
            if kind < 0:
                break
            if kind == 0:
                stack.append((int(program.word_ids[position]),))
                continue
            operation = (unary if kind == 2 else binary)[local]
            name = operation.surface_name or operation.method_name
            field_bind = kind == 1 and operation.method_name == 'bind'
            if kind == 2 or field_bind:
                at = len(stack)-1-(0 if field_bind else position)
                operands = [stack[at]]
            else:
                operands = stack[-2:]
            for i, carried in enumerate(operands):
                expected_views[f'{name}_argin{i+1}'] += len(carried)
            mask = flow_mask(operation)
            results = operands[::-1] if kind == 3 else [tuple(
                word for i, carried in enumerate(operands) if mask & (1 << i) for word in carried)]
            for i, carried in enumerate(results):
                expected_views[f'{name}_argout{i+1}'] += len(carried)
            if kind == 2 or field_bind:
                stack[at] = results[0]
            else:
                stack[-2:] = results
    assert view_counts(parts) == dict(expected_views)
    # Only the kept programs write input/output concept views; the paired
    # scoring and annotation passes above leave these counters unchanged.
    before = view_counts(parts)
    parts.frozen = True
    for program,binary,unary in events:
        observe(program,binary,unary)
    assert view_counts(parts) == before
    malformed = NS(word_ids=torch.tensor([11]),actions=torch.tensor([[0,-1,0],[2,0,2]]))
    _, measured, _ = argument_inventory(formal_arguments([rule('surface_unary',1)]))
    with pytest.raises(ValueError,match='unary position'):
        measured.observe_kept(malformed,(),[rule('surface_unary',1)])
        place_types(measured.owner)
    model.End()


def test_one_word_can_belong_to_several_argument_concepts(chooser):
    _, parts = chooser
    word = parts.owner.interpret.word_for_form('form-0')
    a, b = parts.arguments[:2]
    assert not parts.similarities(word).any()
    parts.add(word, b)
    parts.add(word, a); parts.add(word, a)
    import math
    from placement_fixtures import place_at
    for name in (a,b):
        place_at(parts.owner, parts.concepts[name], [1.,0.,0.,0.])
    scores = parts.similarities(word)
    assert float(scores[parts.index[a]]) == pytest.approx(1.)
    assert float(scores[parts.index[b]]) == pytest.approx(1.)
    assert parts.members(a) == parts.members(b) == (word,)
    before = parts.get_extra_state().clone()
    assert next(row for row in parts.collapse() if row['left']==a and row['right']==b)['cosine'] == 1.
    assert torch.equal(before, parts.get_extra_state())


def test_word_flow_follows_the_catalogue_and_ends_at_a_clause():
    from Language import Grammar
    from PartsOfSpeech import operation_name
    from chunk_fixtures import RETIRED_COMPOSE
    grammar=Grammar();grammar.load_from_grammar_file('complete.grammar')
    rules={operation_name(r):r for r in grammar.rules_upward if operation_name(r)}
    # complete.grammar retired change, verb, modifier and preposition
    # (28e060c45e); their flow is still catalogued, so the test declares
    # them from their retired grammar lines.
    retired=Grammar();retired.configure({'compose': {'rule': list(RETIRED_COMPOSE.values())}})
    retired._reassign_space_roles_from_layer_classes()
    assert not set(RETIRED_COMPOSE) & set(rules)
    rules.update({operation_name(r):r for r in retired.rules_upward if operation_name(r)})
    expected=dict(intersection=3,union=3,add=3,subtract=3,multiply=3,divide=3,
        **{'not':1,'non':1},modifier=1,preposition=2,surface=2,compound=2,
        lower=1,lift=1,verb=1,change=0,part=0,whole=0,implies=0,ask=0,bind=1)
    assert rules['bind'].arity == 2 and rules['bind'].head_role == 1
    assert rules['modifier'].head_role == 1
    for name,mask in expected.items():
        r=rules[name];arity=1 if name=='bind' else len(r.rhs_symbols)
        assert flow_mask(r)==mask
        _, parts, ids = argument_inventory(formal_arguments([r]))
        actions=[[0,-1,i] for i in range(arity)]+[[2 if arity==1 and name!='bind' else 1,0,0]]
        parts.observe_kept(NS(word_ids=torch.tensor(ids[:arity]),
                              actions=torch.tensor(actions)),[r] if arity==2 or name=='bind' else (),[r] if arity==1 and name!='bind' else ())
        place_types(parts.owner)
        for i, word in enumerate(ids[:arity]):
            expected = {f'{name}_argin{i+1}'}
            if mask & (1 << i): expected.add(f'{name}_argout1')
            assert {arg for arg in parts.arguments if word in parts.members(arg)} == expected
        assert sum(view_counts(parts).values()) == arity + sum(bool(mask & (1 << i)) for i in range(arity))
        # The compiled carrier must implement the same flow as the kept journal.
        words=torch.tensor([[[0.,1.],[1.,0.],[3.,4.]]])
        choice=NS(applied=torch.tensor([True]),kind=torch.tensor([1 if arity==2 else 2]),
                  local_op=torch.tensor([0]),position=torch.tensor([1]), stack_arity=None)
        binary,unary=((mask,),()) if arity==2 else ((),(mask,))
        result=update_flow(words,choice,binary,unary)
        if arity==2:
            assert result[0,0].tolist()==[float(bool(mask&1)),float(bool(mask&2))]
            assert torch.equal(result[0,1],words[0,2])
        else:
            assert torch.equal(result[0,1],words[0,1] if mask else torch.zeros(2))
            assert torch.equal(result[0,0],words[0,0]) and torch.equal(result[0,2],words[0,2])
        choice.applied.fill_(False)
        assert torch.equal(update_flow(words,choice,binary,unary),words)
    words=words.expand(7,-1,-1).clone()
    choice=NS(applied=torch.ones(7,dtype=torch.bool),kind=torch.tensor([1,1,1,1,2,2,3]),
              local_op=torch.tensor([0,1,2,3,0,1,0]),position=torch.ones(7,dtype=torch.long), stack_arity=None)
    result=update_flow(words,choice,(0,1,2,3),(0,1))
    assert result[:4,0].tolist()==[[0.,0.],[1.,0.],[0.,1.],[1.,1.]]
    assert result[4,1].tolist()==[0.,0.] and torch.equal(result[5],words[5])
    assert torch.equal(result[6,:2],words[6,:2].flip(0))
    compiled=torch.compile(lambda x:update_flow(x,choice,(0,1,2,3),(0,1)),backend='eager',fullgraph=True)
    torch.testing.assert_close(compiled(words),result,rtol=0,atol=0)
    binary=[rules[name] for name in ('intersection','surface','change','swap')]
    unary=[rules[name] for name in ('not','lower')]
    _, parts, ids = argument_inventory(formal_arguments(binary+unary))
    # lower(a, intersection(black, cat)), then lift that NP with a VP word.
    # The description's two words both cross the declared head operand.
    program=NS(word_ids=torch.tensor(ids),actions=torch.tensor([
        [0,-1,0],[0,-1,1],[0,-1,2],[1,0,0],[1,1,0],
        [0,-1,3],[3,3,0],[3,3,0],[1,2,0],[2,0,0],[2,1,0]]))
    parts.observe_kept(program,binary,unary)
    place_types(parts.owner)
    for word in ids[1:3]:
        for argument in ('intersection_argout1','surface_argin2','surface_argout1','change_argin1'):
            assert word in parts.members(argument)
    assert {arg for arg in parts.arguments if ids[0] in parts.members(arg)} == {'surface_argin1'}
    assert parts.members('change_argin2') == (ids[3],)
    assert not any(parts.members(arg) for arg in ('change_argout1','not_argin1','lower_argin1'))
    # Geometry is independently placed; the old membership centroid is gone.
    from placement_fixtures import place_at
    for name, point in (('intersection_argin1', [1.,0.,0.,0.]),
                        ('intersection_argin2', [0.,1.,0.,0.]),
                        ('intersection_argout1', [1.,1.,0.,0.])):
        place_at(parts.owner, parts.concepts[name], point)
    cosines={(row['left'],row['right']):row['cosine'] for row in parts.collapse()}
    assert cosines['intersection_argin1','intersection_argout1']==pytest.approx(2**-.5)
    assert cosines['intersection_argin2','intersection_argout1']==pytest.approx(2**-.5)


def test_kept_multiply_carries_both_operands_words_into_the_enclosing_np():
    from Language import Grammar
    from PartsOfSpeech import operation_name
    grammar=Grammar();grammar.load_from_grammar_file('complete.grammar')
    rules={operation_name(r):r for r in grammar.rules_upward if operation_name(r)}
    binary=[rules['multiply'],rules['surface']]
    _, parts, ids = argument_inventory(formal_arguments(binary), count=3)
    # lower(a, product(black, cat)): both words survive into lower's head.
    program=NS(word_ids=torch.tensor(ids),actions=torch.tensor([
        [0,-1,0],[0,-1,1],[0,-1,2],[1,0,0],[1,1,0]]))
    parts.observe_kept(program,binary,())
    place_types(parts.owner)
    assert flow_mask(binary[0])==3
    assert {arg for arg in parts.arguments if ids[0] in parts.members(arg)} == {'surface_argin1'}
    for role, word in enumerate(ids[1:], 1):
        assert {arg for arg in parts.arguments if word in parts.members(arg)} == {
            f'multiply_argin{role}', 'multiply_argout1', 'surface_argin2', 'surface_argout1'}
    assert view_counts(parts)['multiply_argout1'] == view_counts(parts)['surface_argout1'] == 2


def test_chooser_adds_input_similarities_directly_and_carries_words(chooser):
    layer, parts = chooser
    x = torch.randn(1,2,4)
    probabilities = torch.zeros(1,2,len(parts.arguments))
    probabilities[0,0,parts.index['lower_argin1']] = .25
    probabilities[0,1,parts.index['lower_argin2']] = .75
    probabilities[0,1,parts.index['surface_unary_argin1']] = .4
    probabilities[0,1,parts.index['lower_argout1']] = .9
    base = layer(x,slots=2)[2]['logits']
    logits = layer(x,slots=2,occupation=probabilities)[2]['logits']
    # A unary rule acts on the end of the vine only: column 2 (the first
    # entry's) is off the menu.
    legal = torch.tensor([0, 1, 3, 4])
    assert torch.isneginf(logits[:, 2]).all()
    torch.testing.assert_close((logits-base)[:, legal], torch.tensor([[1.,0.,.4,0.]]))
    heads = torch.arange(12.).reshape(1,3,4)
    choice = NS(applied=torch.tensor([True]),kind=torch.tensor([1]),local_op=torch.tensor([0]),position=torch.tensor([0]), stack_arity=None)
    assert torch.equal(update_flow(heads,choice,(2,1),())[:,0],heads[:,0])
    assert torch.equal(update_flow(heads,choice,(0,1),())[:,0],torch.zeros_like(heads[:,0]))
    choice.kind.fill_(3)
    assert torch.equal(update_flow(heads,choice,(2,1),())[:,:2],heads[:,:2].flip(1))
    compiled = torch.compile(lambda p:layer(x,slots=2,occupation=p)[2]['logits'],backend='eager',fullgraph=True)
    torch.testing.assert_close(compiled(probabilities),logits,rtol=0,atol=0)


def test_grammar_chooser_has_no_stage_menu(chooser):
    layer, parts = chooser
    logits = layer(torch.randn(1,2,4),slots=2,occupation=torch.ones(1,2,len(parts.arguments)))[2]['logits']
    assert not hasattr(layer,"stage_menu") and not hasattr(layer,"set_stage_menu")
    assert torch.isfinite(logits[:, torch.tensor([0, 1, 3, 4])]).all()
    from np_corpus import corpus, load, DEST
    rows = corpus()
    assert len(rows)==56 and sum(row[0]=='train' for row in rows)==42
    assert sum(row[0]=='eval' and row[3]['family']=='np' for row in rows)==10
    assert len({row[1]['text'] for row in rows}) == 56
    import json
    assert json.loads((DEST/'train.lessons.json').read_text()) == [row[2] for row in rows if row[0]=='train']
    for split in ('train','eval'):
        text, labels = load(split)
        assert text == [row[1] for row in rows if row[0]==split]
        assert labels == {row[1]['id']:row[3] for row in rows if row[0]==split}
    from np_experiment import batches,first_lesson,lesson_stage,STAGES
    training,_ = load('train')
    scheduled=list(batches(training))
    assert len(scheduled)==11 and sorted(index for batch in scheduled for index in batch)==list(range(42))
    assert all(len(training[i]['text'].split())==2 and training[i]['id'].split(':')[1]=='np'
               for batch in scheduled[:2] for i in batch)
    assert all(len(training[i]['text'].split())==3 for batch in scheduled[2:8] for i in batch)
    assert all(training[i]['id'].split(':')[1]=='description' for batch in scheduled[8:] for i in batch)
    first=[row for row in training if first_lesson(row)]
    heldout,_=load('eval')
    assert [row['text'] for row in first]==['a cat','a dog','a bird']
    assert [row['text'] for row in heldout if first_lesson(row)]==['a horse']
    assert list(batches(first))==[[0,1,2]]
    partitions=[[row for row in training if lesson_stage(row)==stage] for stage in STAGES]
    assert [len(part) for part in partitions]==[3,3,12,12,12]
    assert sum(4*len(list(batches(part))) for part in partitions)==44
    assert [sum(lesson_stage(row)==stage for row in heldout) for stage in STAGES]==[1,1,4,4,4]
    # Final brackets include bare controls, even though occurrence credit is
    # restricted to the ten determiner NPs. No model call is needed here.
    from np_experiment import summarize_stage
    _,labels=load('eval')
    results=[dict(id=label['id'],family=label['family'],brackets=True,
        nps=[dict(one_occurrence=True,reduction=True) for _ in label['nps']],
        duplicate_writes=0,occurrence_collisions=0,unexpected_occurrences=0,
        unlowered_clean=True if label['unlowered'] else None) for label in labels.values()]
    final=summarize_stage(results,'final')
    assert final['passed'] and [final['gates'][key]['total'] for key in ('brackets','occurrences')]==[14,10]
    assert final['reports']['unlowered']['total']==4
    controls=[row for row in results if row['unlowered_clean'] is not None]
    for row in controls[:2]:row['brackets']=False
    assert not summarize_stage(results,'final')['gates']['brackets']['passed']
    results[0]['unexpected_occurrences']=1
    # The shared stage-4e contract still rejects unexpected occurrences.
    from constituent_measurement import summarize
    assert not summarize(results)['gates']['occurrences']['passed']
    # NP §5a reports extras, while keeping duplicate and collision gates.
    final=summarize_stage(results,'final')
    assert final['gates']['occurrences']['passed']
    assert final['reports']['unexpected_occurrences']==1


@pytest.mark.parametrize('phase',[
    pytest.param('np_definite',marks=pytest.mark.phase('np_definite')),
    pytest.param('np_description',marks=pytest.mark.phase('np_description'))])
def test_artifact_restoration_retains_weights_and_argument_state_exactly(tmp_path, monkeypatch, phase, restore_phase):
    from Models import BaseModel
    from identity_experiment import make_model,restore_warmup
    from IndependentComponents import _unpack_state
    restore = BaseModel.load_weights
    model = make_model(tmp_path, monkeypatch)
    restore_phase(lambda path: restore_warmup(model,path,restore))  # Asserts every retained tensor, with declared migration.
    parts = model.languageSpace.parts_of_speech
    assert sum(view_counts(parts).values())
    words = tuple(model._concept_owner()._word_definition_ids())[:20]
    for word in words:
        parts.add(word,parts.arguments[0]); parts.add(word,parts.arguments[-1])
    expected = _unpack_state(parts.get_extra_state())
    expected_members={arg:parts.members(arg) for arg in parts.arguments}
    expected_views=view_counts(parts)
    path = tmp_path/'occupation.ckpt'
    model.save_weights(str(path))
    saved_size=parts.get_extra_state().numel()
    model.End()
    fresh=tmp_path/'fresh';fresh.mkdir()
    model=make_model(fresh,monkeypatch)
    parts=model.languageSpace.parts_of_speech
    assert not any(view_counts(parts).values())
    restore_warmup(model,path,restore)
    assert _unpack_state(parts.get_extra_state()) == expected
    assert {arg:parts.members(arg) for arg in parts.arguments} == expected_members
    assert view_counts(parts) == expected_views
    from GrammarCheckpoint import align,catalog
    damaged = model.state_dict()
    key = next(key for key in damaged if key.endswith('.parts_of_speech._extra_state'))
    del damaged[key]
    with pytest.raises(ValueError,match='missing its argument concept state'):
        align(model,damaged,catalog(model))
    with pytest.raises(ValueError,match='missing its argument concept state'):
        align(model,damaged,None)
    model.End()
