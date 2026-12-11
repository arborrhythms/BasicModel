"""The 6.2 certificates use native rows, the grammar scorer and real episodes."""
from order_fixtures import force_order
from dataclasses import replace
from types import SimpleNamespace
import ast
from pathlib import Path
import pytest
import torch

from Language import Grammar, OperationSelectionLayer
from Layers import WhatInteractionMemory, Error
from Memory import LTM0
from Meaning import ConceptualMeaning, ClosingImage
from Models import BasicModel
from Queries import GrammaticalThoughtRegistry, THOUGHT_EXECUTORS
from ThoughtReferences import bindings, evidence_pair, has_open_slots, open_slots, with_slots
from meaning_fixtures import unsupported as question
from test_cs_symbol_table import _cs


def world():
    cs = _cs()
    with torch.no_grad():
        cs.similarity_codebook.W.copy_(cs.similarity_codebook.W.sigmoid())
    grammar = Grammar()
    grammar.load_from_grammar_file('complete.grammar')
    registry = GrammaticalThoughtRegistry.install(cs, grammar)
    refs = tuple(('sym', cs.new_concept()) for _ in range(3))
    for ref in refs:
        force_order(cs, ref[1], 0)
        row = cs._csw_concept_row(0, ref[1])
        # This relation-calculus fixture supplies native cube coordinates.
        # Seating now installs an ID seed, after the bank-wide setup above.
        with torch.no_grad():
            cs.similarity_codebook.W[row].sigmoid_()
    store = LTM0(cs.outputShape[-1], capacity=128)
    memory = WhatInteractionMemory(batch=1, capacity=128, detach_mode='episode')
    model = BasicModel()
    model.spaces = []
    model.eval()
    model.attention_budget = 64
    from ClauseRow import attach_clause_index
    attach_clause_index(model, store, cs)
    object.__setattr__(model, 'conceptualSpace', cs)
    object.__setattr__(model, 'grammatical_thoughts', registry)
    object.__setattr__(model, 'symbolSpace', SimpleNamespace(ltm_store=store,
        what_memory=memory, grammatical_thoughts=registry))
    from clock_fixtures import install
    install(model)
    object.__setattr__(cs, '_model', model)
    model.shared_grammar = OperationSelectionLayer(d_model=cs.outputShape[-1])
    object.__setattr__(model, 'languageSpace', SimpleNamespace(
        language_layer=SimpleNamespace(operation_layer=model.shared_grammar)))
    return model, registry, store, refs


def open_part(registry, reference, open_role):
    """A part question whose operand at ``open_role`` (0 or 2) is unfilled.

    The complete grammar's ``part`` has no executable open-role form; the
    controller's own relation pattern declares the Part relation it asks.
    """
    from ThoughtStream import query_pattern
    closed = registry.form('part', reference, reference)
    left, right = (None, reference) if open_role == 0 else (reference, None)
    return query_pattern(closed, 'part', left, right)


def run(model, q, **kwargs):
    score = kwargs.pop("score", None)
    with model._query_boundary_scope((0,)):
        if score is not None:
            from whole_path_fixtures import thoughts
            return thoughts(model, q, score, **kwargs)
        return model.run_selected_thought(q, **kwargs)


def chain_world(monkeypatch):
    model, registry, store, (a,b,c) = world()
    for left,right in ((a,b),(b,c)):
        store.append_relation(left[1], right[1], truth_plus=1.)
    chosen=[]
    def choose(root,active,actions,**kwargs):
        if None in actions and len(chosen) == 3:
            return None
        if len(chosen) == 2:
            from ThoughtChunks import held
            resident = dict(held(model.conceptualSpace.stm, 0))
            for action in actions:
                if action is not None and action.semantic_id == 'infer' and not action.open_roles:
                    premise = resident.get(action.request.role_refs[0][1])
                    rule = resident.get(action.request.role_refs[2][1])
                    if (premise is not None and rule is not None
                            and premise.role_refs[0] == a and premise.role_refs[2] == b
                            and rule.role_refs[0] == b and rule.role_refs[2] == c
                            and bindings(action.request).get('_infer_direction') == (0,2)):
                        chosen.append(action)
                        return action
        for action in actions:
            if action is not None and action.semantic_id=='recall' and action.request.constituents:
                q=action.request.constituents[0]
                if q.role_refs[0] == (a if not chosen else b) and (
                        q.role_refs[2] is None if not chosen else q.role_refs[2]==c):
                    chosen.append(action)
                    return action
        raise AssertionError('missing serial chain candidate')
    monkeypatch.setattr(model,'_choose_selected_thought_action',choose)
    return model,registry,store,(a,b,c),chosen


def test_chain_two_queries_one_conclusion_and_both_witnesses(monkeypatch):
    model,registry,store,(a,b,c),chosen=chain_world(monkeypatch)
    result=run(model,registry.form('part',a,c),work_budget=64)
    assert [r.operation for r in result.records if r.kind=='thought']==['recall','recall','infer','conclude']
    assert len(chosen)==3 and not open_slots(result.meaning)
    assert evidence_pair(result.meaning)==(1.,0.)
    saved=store.row(len(store)-1)
    assert saved['evidence']==(1.,0.)
    assert store.referent_of(len(store)-1) == a
    assert set(bindings(result.meaning)['_thought_witnesses'])=={
        ('sym',store.parts.find(a[1],b[1])),('sym',store.parts.find(b[1],c[1]))}
    assert saved['meaning'].role_refs[0] == a
    stop = store.when_start
    torch.testing.assert_close(saved['point'][:stop], result.meaning.roles[2,:stop])


def test_open_references_and_bound_surface_are_independent_of_thinking(monkeypatch):
    model,registry,store,(a,b,c)=world()
    q=registry.form('part',a,c)
    assert open_slots(q)==() and not has_open_slots(q)
    bound=replace(with_slots(q,(),pair=(1.,0.)))
    assert not open_slots(bound)
    from meaning_fixtures import replay_first_choice
    replay_first_choice(model, monkeypatch, -1)
    assert not run(model,bound).records
    relation=question(replace(q,role_refs=(a,None,c)),(('relation',1),))
    assert open_slots(relation)==(('relation',1),)
    referent=open_part(registry,a,2)
    assert open_slots(referent)==(('referent',2),)


def test_conclude_gate_and_exhaustion_question(monkeypatch):
    model,registry,store,(a,b,c)=world()
    def illegal(*args,**kwargs):return None
    monkeypatch.setattr(model,'_choose_selected_thought_action',illegal)
    with pytest.raises(ValueError,match='conclude'):
        run(model,question(open_part(registry,a,2)),work_budget=16)
    model._end_finished_selected_thought_episodes()
    result=run(model,question(open_part(registry,a,2)),work_budget=0)
    assert has_open_slots(result.meaning)
    assert result.records[0].kind == 'begin' and result.records[-1].kind == 'finish'


def test_thought_uses_existing_compose_scorer_and_owner_credit():
    model,registry,store,(a,b,c)=world()
    model.train()
    model.errors.clear()
    result=run(model,registry.form('define',a,a),work_budget=20,
               score=lambda result:float(has_open_slots(result.meaning)))
    assert model._selected_thought_chooser(result.meaning) is model.shared_grammar
    assert not hasattr(model,'selected_thought_choosers')
    assert model._fixture_path_audit is not None
    value=model._fixture_path_credit['surrogate']
    if value is not None:
        value.backward()
        assert any(p.grad is not None for p in model.shared_grammar.chooser.parameters())


def test_credit_sign_and_exact_tie():
    from whole_path_fixtures import thought_surrogate as surrogate
    parameter=torch.nn.Parameter(torch.tensor([.2,-.1]))
    probability=parameter.softmax(0)
    trace=dict(eligible=[True,True])
    other=dict(choices=[dict(probability=probability[1],alternatives=1)])
    value=surrogate(trace,other,0,(2.,.1))
    value.backward()
    assert parameter.grad[1]<0 and parameter.grad[0]>0
    tie = surrogate(trace,other,0,(1.,1.))
    assert tie == 0 and not tie.requires_grad


def test_not_exchanges_both_poles_and_preserves_content():
    model,registry,store,(a,b,c)=world()
    source=with_slots(registry.form('part',a,b),(),pair=(.3,.8))
    with model._query_boundary_scope((0,)):
        from QueryWork import QueryWorkBudget
        work=QueryWorkBudget(32)
        request=registry.form('not',source)
        context=model._thought_grammar_context(request,row=0,work=work,continuation=None)
        result=registry.execute(request,context)
    assert result.evidence['support_true']==.8 and result.evidence['support_false']==.3
    assert torch.equal(result.evidence['meaning'].roles,source.roles)


def test_operations_all_declare_pairs_and_ast_never_returns_scalar():
    # Check both the installed grammar and all compatibility descriptors.
    _, registry, _, _ = world()
    active = {'ask', 'bind', 'recall', 'not', 'exist', 'part', 'infer', 'intuit', 'implies',
              'non', 'define', 'act', 'measure', 'is-a', 'has-a', 'boundary', 'internalIdentity',
              'externalIdentity', 'isomorphicIdentity', 'referentialIdentity'}
    assert set(registry.executable_operation_ids) == active
    assert {name for name, item in THOUGHT_EXECUTORS.items() if not item.evidence_pair} == {'act'}
    source=Path('bin/ThoughtFaces.py').read_text()
    tree=ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node,ast.Return):
            assert not isinstance(node.value,(ast.Constant,ast.BinOp,ast.UnaryOp))
            assert not (isinstance(node.value,ast.Call) and isinstance(node.value.func,ast.Name)
                        and node.value.func.id in ('float','int','bool'))


def test_nested_ask_shares_budget_but_recall_returns_no_binding(monkeypatch):
    model,registry,store,(a,b,c)=world()
    model.conceptualSpace.add_whole(a[1],b)
    store.append_relation(a[1],b[1],truth_plus=1.)
    store._concept_owner()._concept_allocator.singletons.add(b[1])
    child=open_part(registry,b,0)
    outer=registry.form('ask',child)
    from meaning_fixtures import replay_thought_plan
    from itertools import chain, repeat
    replay_thought_plan(model, monkeypatch, chain(['ask'], repeat('recall')))
    result=run(model,outer,work_budget=64)
    assert open_slots(result.meaning)
    assert evidence_pair(result.meaning)==(0.,0.)
    assert result.work.spent==model._what_memory().thought_state().work_spent
    assert [r.kind for r in result.records].count('descend')==1
    assert [r.kind for r in result.records].count('return')==1
    assert result.work.spent > 0


def test_omission_is_visible_to_thought_without_writing_a_negative_belief(monkeypatch):
    from ThoughtClosing import close
    from Understanding import SentenceEndState
    from Layers import MeaningExpectation
    model,registry,store,(a,b,c)=world()
    predicted=registry.form('part',a,b)
    keys=predicted.roles.clone()
    logits=torch.full((3,2),-60.);logits[2,0]=60.
    prior=MeaningExpectation(keys,torch.tensor([-60.,-60.,60.]),
        symbol_keys=keys,symbol_logits=logits,symbol_ids=torch.arange(3),symbol_orders=torch.zeros(3,dtype=torch.long))
    observed=replace(predicted,roles=torch.zeros_like(keys))
    image=ClosingImage.form(observed.roles,keys,prior.confidence,
        prediction=prior,occupied=torch.zeros(3,dtype=torch.bool),gain=1.)
    assert not image.conceived.any()
    source=store.append_meaning(ConceptualMeaning.from_description(predicted.roles[0]),evidence=(1.,0.))
    assert float(image.omission[2, 0]) > .5
    seen = []
    def conclude(meaning, **kwargs):
        seen.append(model._thought_image)
        return SimpleNamespace(records=(), meaning=meaning)
    monkeypatch.setattr(model, 'run_selected_thought', conclude)
    model._sentence_fields = {}
    close(model, [SentenceEndState(observed)], sentence=0, ready=[0], images={0: image},
          pending=[SimpleNamespace(prediction=prior, source_occurrences=(store.occurrence_of(source),))])
    assert len(seen) == 1 and seen[0] is image
    assert len(store) == 1 and store.row(source)['evidence'] == (1., 0.)


def test_modus_ponens_requires_premise_and_implication_witnesses(monkeypatch):
    model,registry,store,(p,q,_)=world()
    premise=replace(ConceptualMeaning.from_description(registry._payload(p)),role_refs=(p,None,None))
    source=store.append_meaning(premise,evidence=(.8,.2))
    for ref in (p,q):
        model.conceptualSpace._concept_allocator.symbol_types.setdefault(ref[1],set()).add('situation')
    rule=store.append_relation(p[1],q[1],truth_plus=.9)
    from test_thought_infer import invoke
    from ThoughtChunks import attach
    from ThoughtStream import query_pattern
    memory = model._what_memory()
    attach(memory, model.conceptualSpace.stm)
    goal = registry.form('part', p, q)
    memory.begin_thought_episode(goal, work_budget=128, opened_by_chooser=True)
    premise_read = invoke(model, registry, registry.form('recall', query_pattern(goal, 'truth', store.occurrence_of(source), None)))
    rule_read = invoke(model, registry, registry.form('recall', query_pattern(goal, 'implies', p, q)))
    from ThoughtChunks import read
    stm = model.conceptualSpace.stm
    premise = read(stm, tuple(store.entry_time(source).tolist()), 0)
    from ThoughtChunks import held
    rule_value = next(value for _,value in held(stm,0) if bindings(value).get('_rule_row') == rule)
    result = invoke(model, registry, registry.form('infer', premise, rule_value))
    assert evidence_pair(result.evidence['meaning']) == pytest.approx((.8, 0.))
    assert set(bindings(result.evidence['meaning'])['_thought_witnesses']) == {store.occurrence_of(source), rule}
    assert store.part_row(rule[1])['evidence'] == pytest.approx((.9, 0.))


def test_expectation_only_credit_does_not_enter_departure_comparison():
    from whole_path_fixtures import thought_surrogate
    model,registry,store,(a,b,c)=world()
    parameter=torch.nn.Parameter(torch.tensor([.2,-.1]))
    probability=parameter.softmax(0)
    trace=dict(eligible=[True,True])
    other=dict(choices=[dict(probability=probability[1],alternatives=1)])
    value = thought_surrogate(trace,other,0,(0.,0.))
    assert value == 0 and not value.requires_grad
    assert parameter.grad is None
    assert not hasattr(model,'_pending_thought_credit')


def contained_pair(registry, part, whole):
    """Give the child exact positive support without relying on random codes."""
    from Queries import _existing_row
    book = registry.space.similarity_codebook.W
    with torch.no_grad():
        book[_existing_row(registry.space, part)].fill_(.25)
        book[_existing_row(registry.space, whole)].fill_(.75)


def pending_part(registry, part, whole):
    """A named forward reference retains its content until the operand is bound."""
    request = registry.form('part', part, whole)
    data = dict(bindings(request), _forward_references=((0, part[1]),))
    return question(replace(request, bindings=data), (('referent', 0),))


def credit_chain_world(monkeypatch):
    """An explicit free operand and a recorded first departure own the credit."""
    from ThoughtStream import slots
    from Queries import ThoughtOperationCandidate
    import WalkTrials
    model, registry, store, (a,b,c) = world()
    store.append_relation(a[1], b[1], truth_plus=1.)
    store._concept_owner()._concept_allocator.singletons.add(b[1])
    contained_pair(registry, a, b)
    goal = pending_part(registry, a, b)
    def candidate(name, meaning):
        return ThoughtOperationCandidate(registry.operation_spec(name),meaning,())
    direct=candidate('part',registry.form('part',c,a))
    first=candidate('part',registry.form('part',a,b))
    negate=candidate('not',registry.form('not',registry._payload(a)))
    def menu(registry,root,active,current,records,descriptions=(), *, stm):
        if not has_open_slots(current):return ()
        return (direct,first) if not slots(records) else (negate,)
    monkeypatch.setattr('ThoughtStream.candidates',menu)
    capture=WalkTrials.capture_thought_fork
    def first_departure(model, trace, meter, **continuation):
        if 'fork' not in trace:
            capture(model,trace,meter,**continuation)
    monkeypatch.setattr(WalkTrials,'capture_thought_fork',first_departure)
    with torch.no_grad():
        scorer = model.shared_grammar.chooser
        if not hasattr(scorer, 'reference_choice'):
            scorer.mlp[-1].weight.zero_()
            scorer.mlp[-1].bias.zero_()
    from meaning_fixtures import replay_first_choice
    replay_first_choice(model,monkeypatch,0)
    model.train()
    model.errors.clear()
    return model,registry,store,goal,(direct.request,first.request)


def test_answer_credit_moves_shared_chooser_toward_the_completed_chain(monkeypatch):
    model,registry,store,goal,menu=credit_chain_world(monkeypatch)
    chooser=model.shared_grammar
    # The policy sees relative row times and the held observation, rather
    # than the source goal's absolute time band. Measure the policy at the
    # actual departure on which its score-function credit was computed.
    observed = []
    logits = chooser.thought_logits
    def capture(active, requests, **reads):
        if len(requests) == len(menu) and all(request is not None for request in requests):
            observed.append((active.detached(), tuple(request.detached() for request in requests)))
        return logits(active, requests, **reads)
    monkeypatch.setattr(chooser, 'thought_logits', capture)
    result=run(model,goal,work_budget=64,
            score=lambda result:float(has_open_slots(result.meaning)))
    assert model._fixture_path_audit['explore_kept']
    assert tuple(item[1] for item in model._fixture_path_audit['components'])==(1.,0.)
    assert model._fixture_path_audit['costs'][0] > model._fixture_path_audit['costs'][1]
    assert not has_open_slots(result.meaning)
    value=model._fixture_path_credit['surrogate']
    assert value is not None
    active, requests = observed[-2]  # selected policy, before its raw proposal
    before = logits(active, requests).softmax(-1)[0,1].detach()
    optimizer=torch.optim.SGD(chooser.parameters(),lr=.1)
    optimizer.zero_grad();value.backward();optimizer.step()
    assert logits(active, requests).softmax(-1)[0,1]>before
    model.eval()
    model._what_memory().end_what_episode()
    learned=run(model,goal,work_budget=64)
    assert [r.operation for r in learned.records if r.kind=='thought']==['part','conclude']
    assert not open_slots(learned.meaning)
    assert store.part_row(store.parts.find(learned.meaning.role_refs[0][1],goal.role_refs[2][1]))['evidence']==(1.,0.)




def test_pair_argument_and_conceptual_extent_keep_both_lanes():
    model,registry,store,(a,b,c)=world()
    from QueryWork import QueryWorkBudget
    with model._query_boundary_scope((0,)):
        q=registry.form('not',(.2,.7))
        result=registry.execute(q,model._thought_grammar_context(q,row=0,
            work=QueryWorkBudget(16),continuation=None))
    assert (result.support_true,result.support_false)==pytest.approx((.7,.2))
    from Queries import ThoughtConceptualCapability
    from reasoning import TruthGroundedReasoner
    cap=ThoughtConceptualCapability(model.conceptualSpace,TruthGroundedReasoner.equal)
    object.__setattr__(cap,'_ThoughtConceptualCapability__form_width',4)
    value=torch.tensor([1.,0.,0.,0.,.3,0.,.8,0.])
    assert cap.extent(value)['support_true']==pytest.approx(.3)
    assert cap.extent(value)['support_false']==pytest.approx(.8)
    torch.testing.assert_close(cap.negate(value),torch.tensor([1.,0.,0.,0.,.8,0.,.3,0.]))


@pytest.mark.parametrize('surface', ['?', 'who', 'which', 'unicorn'])
def test_open_closing_and_later_binding_are_reference_driven(surface):
    from ThoughtClosing import closing_question, close
    from ClauseRow import Clause
    from Understanding import SentenceEndState
    model,registry,store,(a,b,c)=world()
    source=ConceptualMeaning.from_description(torch.linspace(0.,1.,model.conceptualSpace.nDim))
    clause=Clause(source,point=source.roles[0],evidence=(0.,0.))
    parsed=replace(source) if surface!='unicorn' else None
    q=closing_question(source,clause,parsed,SimpleNamespace(lexical_forms=(surface,)))
    assert q is not None and open_slots(q)
    q=replace(q,bindings=dict(bindings(q),_forward_references=((0, a[1]),)))
    model.attention_budget=0
    model._sentence_fields={}
    fields=[SentenceEndState(source,query=q)]
    with model._query_boundary_scope((0,)):
        close(model,fields,sentence=0,ready=(0,))
    assert store.row(0)['trust'] == 0
    assert len(model._last_closing_thoughts)==1
    # This boundary fixture bypasses compose/ReferenceClose. Supply the
    # kept anonymous token explicitly; a bare equality is never a binder.
    pool = model.conceptualSpace.mtm
    pool.open(store.occurrence_of(0), kind=None, when=0,
              value=source.roles[0], reading=a[1])
    # A new occurrence can fill the earlier null. Its source address remains
    # distinct from the question's address and from the new inference.
    supplied=with_slots(replace(source,role_refs=(b,None,None)),(),pair=(1.,0.))
    copular=registry.form('define',a,b)
    copular=with_slots(replace(copular,role_refs=(None,copular.role_refs[1],b),
        bindings=dict(bindings(copular),_equality=True,_forward_references=((0,a[1]),))),
        (('referent',0),),pair=(1.,0.))
    index=store.append_meaning(supplied,evidence=(1.,0.))
    pool.bind(store.occurrence_of(0), store.occurrence_of(index),
              kind=b[1], when=1, value=supplied.roles[0], reading=b[1])
    address=store.occurrence_of(0)
    assert store.occurrence_of(0)==address
    assert not open_slots(store.meaning_of(0))
    assert store.meaning_of(0).role_refs[0]==b
    assert open_slots(store.raw_meaning_of(0))
    assert store.occurrence_of(index) in bindings(store.meaning_of(0))['_thought_witnesses']
    assert not hasattr(model,'_open_thought_rows')
    # Reusing the same surface after a successful binding opens no episode.
    bound_clause=Clause(supplied,point=supplied.roles[0],refs=(b[1],-1,-1),evidence=(1.,0.))
    assert closing_question(supplied,bound_clause,replace(supplied),
        SimpleNamespace(lexical_forms=(surface,))) is not None


def test_answer_credit_is_complete_before_document_end():
    from whole_path_fixtures import thought_surrogate
    model,registry,store,(a,b,c)=world()
    parameter=torch.nn.Parameter(torch.zeros(2))
    probability=parameter.softmax(-1)[1]
    value = thought_surrogate(dict(eligible=[True]),
        dict(choices=[dict(probability=probability,alternatives=1)]),0,(1.,.5))
    assert not hasattr(model,'_pending_thought_credit')
    value.backward()
    assert parameter.grad[1]<0


def event_world(positions):
    """Two chronological idea occurrences and their conditional pair."""
    from Memory import OCCURRENCE
    model,registry,store,(a,b,_)=world()
    events=[None,None]
    for index in sorted(range(2), key=lambda index: positions[index]):
        ref=(a,b)[index]
        store._model_present=lambda:10*positions[index]
        meaning=ConceptualMeaning.from_description(registry._payload(ref))
        sentence=store.append_meaning(meaning,evidence=(.8,.1))
        events[index]=store.occurrence_of(sentence)
    store.append_relation((OCCURRENCE,events[0][-1]),(OCCURRENCE,events[1][-1]),truth_plus=1.)
    return model,registry,store,events,registry.form('part',a,b)


@pytest.mark.parametrize('positions,known', [((1,2),True),((2,1),False)])
def test_event_implication_reads_endpoint_when_order(monkeypatch,positions,known):
    model,registry,store,events,base=event_world(positions)
    from test_thought_infer import invoke
    from ThoughtChunks import attach
    from ThoughtStream import query_pattern
    memory = model._what_memory()
    attach(memory, model.conceptualSpace.stm)
    goal = replace(base, role_refs=(events[0], base.role_refs[1], events[1]))
    memory.begin_thought_episode(goal, work_budget=128, opened_by_chooser=True)
    premise = invoke(model, registry, registry.form('recall', query_pattern(goal, 'truth', events[0], None)))
    rule = invoke(model, registry, registry.form('recall', query_pattern(goal, 'implies', *events)))
    assert bool(rule.evidence.get('frames')) is known
    if known:
        from ThoughtChunks import read, held
        stm = model.conceptualSpace.stm
        premise_value = read(stm, tuple(store.entry_time(store.location(events[0])).tolist()), 0)
        witness = rule.evidence['frames'][0]['occurrence']
        rule_value = next(value for _, value in held(stm,0) if bindings(value).get('_rule_row') == witness)
        result = invoke(model, registry, registry.form('infer', premise_value, rule_value))
        assert evidence_pair(result.evidence['meaning']) == pytest.approx((.8, 0.))
        assert result.evidence['meaning'].role_refs[0] == events[1]
        assert set(events).issubset(bindings(result.evidence['meaning'])['_thought_witnesses'])
        from Memory import OCCURRENCE
        assert store.parts.find((OCCURRENCE,events[0][-1]),(OCCURRENCE,events[1][-1])) is not None
    else:
        assert (rule.support_true, rule.support_false) == (0., 0.)




def test_shared_neighbor_is_recovered_in_the_graph_without_a_taxonomy_reader():
    import IntensionProcess as graph
    from test_graph_idea_homomorphism import _taxonomy_fixture, _positive_active_rows
    t = _taxonomy_fixture()
    wheel, pedal = (graph.extend_row(t.cs, row) for row in (t.wheel, t.pedal))
    shared = graph.graph_overlap(wheel, pedal)['field']
    assert t.bicycle in _positive_active_rows(shared)
    assert t.airplane not in _positive_active_rows(shared)
    seeds = torch.zeros_like(shared)
    seeds[[t.wheel, t.pedal], 0, 0, 0] = 1.
    whole, = _positive_active_rows(graph.intend(t.cs, seeds))
    assert whole == t.bicycle

    from test_thought_model_fixture import model_for
    from ThoughtReferences import fill
    registry = model_for(t.cs).grammatical_thoughts
    a, b = (('sym', t.cs.concept_id_at_row(row)) for row in (t.wheel, whole))
    goal = open_part(registry, a, 2)
    resolved = fill(goal, dict(reference=b, binding_value=registry._payload(b),
                               support_true=1., support_false=0.), witnesses=(a, b))
    assert not open_slots(resolved) and resolved.role_refs[2] == b
    assert evidence_pair(resolved) == (1., 0.)
    assert bindings(resolved)['_thought_witnesses'] == (a, b)
    with pytest.raises(ValueError,match='open'):
        registry.form('part',a,open_roles=('argin2',))
    descriptor=THOUGHT_EXECUTORS['part']
    assert not any(name in ('ltm','taxonomy') for name,_ in descriptor.method_grants)


@pytest.mark.parametrize('mode', ['bind', 'pronoun'])
def test_null_binder_candidate_survives_native_journal_and_closing(mode):
    from ReferenceContext import ReferenceBank, prepare_operands
    from test_sentence_references import language_and_program
    from reading_fixtures import finish_reading
    from ThoughtClosing import closing_question
    language, entry = language_and_program(mode)
    window=entry.leaves[None]
    ids=entry.concept_ids[None]
    bank=ReferenceBank(ids.new_empty(1,0),window.new_empty(1,0,4),
        torch.zeros(1,0,dtype=torch.bool),torch.zeros(1,0,dtype=torch.bool),
        window[:,0],torch.zeros(1,dtype=torch.bool),column_ids=ids.new_empty(0))
    proposed=prepare_operands(window,ids,torch.zeros_like(ids),torch.arange(2)[None],
        orders=entry.leaf_orders[None], rules=language._compose_binary_rules,unary_rules=(),bank=bank,live=None,
        active=torch.ones(1,2,dtype=torch.bool))
    assert proposed['binary_valid'][0,0,0]
    assert proposed['binary_refs'][0,0,0,0] == -1
    refs=proposed['binary_refs'][0,0,0]
    entry=replace(entry,reference_ids=refs,reference_values=torch.stack((
        proposed['left'][0,0,0],proposed['right'][0,0,0])))
    clause=finish_reading(language,entry)
    assert clause.refs[0] == -1
    assert ('referent',0) in open_slots(clause.meaning)
    assert closing_question(clause.meaning,clause,program=entry) is not None


def test_thought_nested_writer_is_restricted_and_preflights_capacity():
    from ThoughtStream import write
    model,registry,store,(a,b,c)=world()
    child=registry.form('part',a,b)
    parent=registry.form('ask',child)
    with pytest.raises(ValueError, match='multi-role thought'):
        write(model,parent,row=0)
    store.reset()
    child = with_slots(ConceptualMeaning.from_description(registry._payload(a)), (), pair=(1.,0.))
    parent = with_slots(replace(ConceptualMeaning.from_description(registry._payload(b)),
        role_refs=(('constituent',0),None,None), constituents=(child,)), (), pair=(1.,0.))
    write(model,parent,row=0)
    assert len(store)==2 and store.meaning_of(1).role_refs[0]==store.occurrence_of(0)
    # Capacity is derived at construction, never resized for the fixture.
    from Memory import LTM0
    small = LTM0(store.nDim, capacity=1)
    model.symbolSpace.ltm_store = small
    with pytest.raises(OverflowError,match='forgetting'):
        write(model,parent,row=0)
    assert len(small)==0


def test_expectation_trains_predictor_without_moving_departure_chooser(monkeypatch):
    from Layers import SymbolExpectation
    from test_sentence_expectation import admit as expose
    model,registry,store,goal,menu=credit_chain_world(monkeypatch)
    # Isolate expectation's ownership from the episode's own work credit.
    monkeypatch.setattr(model, 'WHAT_STEP_COST', 0.)
    discourse=SymbolExpectation(4,8,8,concept_dim=8)
    discourse.set_symbol_bank(torch.eye(discourse.concept_dim))
    model.symbolSpace.expectation=discourse
    expose(discourse,goal.roles*.25)
    before=model.shared_grammar.thought_logits(goal,menu).detach().clone()
    run(model,goal,work_budget=64)
    assert model._last_thought_comparison is None
    assert model.errors.total(objective='chooser') is None
    assert not hasattr(model,'_pending_thought_credit')
    expose(discourse,goal.roles)
    assert len(discourse.situation_references()) == 2
    torch.testing.assert_close(model.shared_grammar.thought_logits(goal,menu),before)
