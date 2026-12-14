from action_fixtures import action_with_basis
"""Kept observations credit a retained verb event once, across sentences."""
from chunk_fixtures import context as chunk_context
from dataclasses import replace
from types import SimpleNamespace

import torch

from Layers import Error
from MeaningKernels import MeaningAction
from Memory import MediumTermMemory
from VerbLearning import observe


def record(f, tree, frames=()):
    """Fixed operations over prepended identities and the production journal."""
    from chunk_fixtures import record as record_chunks
    return record_chunks(f,tree,frames=frames,names=('subject',))[0]



def test_two_kept_sentences_join_the_copular_observation_and_teach_once(monkeypatch):
    from ClauseJournal import finish_clause
    from ReferenceContext import SituationAddress
    from test_clause_acceptance import SentenceFixture
    f = SentenceFixture(monkeypatch)
    # The verb teacher learns the retired clause rule's state change; this
    # test declares that rule.
    from chunk_fixtures import declare_compose
    declare_compose(f, 'change')
    action = action_with_basis(f.cs.nDim, capacity=2)  # the fixture concept width (_D)
    for word, value in (('subject', .2), ('move', .3), ('property', .4)):
        symbol = f.noun(word, order=int(word == 'subject'))
        with torch.no_grad():
            f.cs.similarity_codebook.W[f.cs._concept_row_of(symbol)].fill_(value)
    f.ops['change'] = SimpleNamespace(compose=lambda a, b: action(a, b))
    from chunk_fixtures import higher_word
    higher_word(f, 'subject')
    resolver, errors = f.cs.components.reference_close, Error()
    def close(tree, frames=(), position=0):
        clause = finish_clause(f.language, record(f, tree, frames), registry=f.registry)
        plan = resolver.preview(clause, chunk_context(resolver, frames))
        kept = resolver.prepare(clause, plan)
        written = {}
        row = f.store.write_clause(kept, written_rows=written, )
        resolver.commit(plan, row, written, document='teacher', position=position, training=True,
                        verb_action=action)
        return SituationAddress(f.store.occurrence_of(row),
            symbols=written.get(('symbols', id(kept)), ()),
            activations=written.get(('activations', id(kept)), ())).read(f.store)
    frame = close(('change', ('lower_unary', 'subject'), 'move'))
    token = next(key for key, entry in f.cs.mtm.entries.items() if entry.events)
    assert not resolver.last_verb_observation
    close(('part', ('bind', 'subject'), 'property'), (frame,), position=1)
    assert len(resolver.last_verb_observation) == 1
    assert resolver.last_verb_observation[0]['token'] == token
    torch.testing.assert_close(f.cs.mtm.value_of(token), torch.full((f.cs.nDim,), .4))
    assert sum(event.taught for event in f.cs.mtm.entries[token].events) == 1
    assert errors.total(objective='reconstruction') is None
    assert action.readout.grad is None


def test_observed_state_trains_readout_once_without_concept_gradients():
    mtm = MediumTermMemory()
    token, event = ('ltm', 'unit', 1), ('ltm', 'unit', 2)
    before = torch.tensor([.2, .3, 0., .4, .2, .3, 0., .4], requires_grad=True)
    verb = torch.full((8,), .2, requires_grad=True)
    action = action_with_basis(8, capacity=2)
    from memory_fixtures import attach, put
    owner, store = attach(mtm, 8, 'verb-state')
    put(store, token, before)
    put(store, event, before)
    mtm.open(token, kind=11, value=before, when=1)
    mtm.event(token, event, verb=12, role=0, when=2, before=before, basis=-1, verb_meaning=verb)
    previous = dict(mtm.entries)
    observed = torch.tensor([.3, .4, .8, .45, .3, .4, .8, .45], requires_grad=True)
    following = ('ltm', store.address_domain, 3)
    put(store, following, observed)
    mtm.bind(token, following, kind=11, when=3, value=observed)
    errors = Error()
    report = observe(action, mtm, previous, {token})
    assert len(report) == 1 and report[0]['defined'] == 6
    assert errors.total(objective='reconstruction') is None
    assert action.readout.grad is None
    assert before.grad is None and observed.grad is None and verb.grad is None
    expected = action.teacher(before, observed, verb, group=torch.tensor(-1))
    assert report[0]['error'] == float(expected.detach())
    assert observe(action, mtm, dict(mtm.entries), {token}) == []
    copy = MediumTermMemory()
    copy.restore(mtm.state())
    assert copy.entries[token].events[0].taught
    torch.testing.assert_close(copy.entries[token].events[0].before, before.detach())


def test_copular_join_is_kept_and_fires_the_previous_verb_teacher(monkeypatch):
    from test_clause_acceptance import SentenceFixture
    from test_identity_threading import recorded_identity_reading
    from ClauseJournal import finish_clause
    from test_medium_term_memory import keep, mention
    from ReferenceContext import SituationAddress
    from ClauseRow import Clause, ClausePredicate
    from Meaning import ConceptualMeaning
    f = SentenceFixture(monkeypatch)
    # The verb teacher learns the retired clause rule's state change; this
    # test declares that rule.
    from chunk_fixtures import declare_compose
    declare_compose(f, 'change')
    action = action_with_basis(f.cs.nDim, capacity=2)  # the fixture concept width (_D)
    for word, value in (('subject', .2), ('move', .3), ('property', .4)):
        symbol = f.noun(word, order=int(word == 'subject'))
        with torch.no_grad():
            f.cs.similarity_codebook.W[f.cs._concept_row_of(symbol)].fill_(value)
    f.ops['change'] = SimpleNamespace(compose=lambda a, b: action(a, b))
    from chunk_fixtures import higher_word
    higher_word(f, 'subject')
    entry, _, _ = recorded_identity_reading(f, ('change', ('lower_unary', 'subject'), 'move'))
    clause = finish_clause(f.language, entry, registry=f.registry)
    resolver = f.cs.components.reference_close
    plan = resolver.preview(clause, chunk_context(resolver, ()))
    prepared = resolver.prepare(clause, plan)
    written = {}
    row = f.store.write_clause(prepared, written_rows=written, )
    resolver.commit(plan, row, written, document='unit', position=0, training=True, verb_action=action)
    token = next(key for key, value in f.cs.mtm.entries.items() if any(event.before is not None for event in value.events))
    prior = f.cs.mtm.value_of(token).clone()
    # The second sentence is a fixed part operation on the retained subject.
    from chunk_fixtures import Walk, choice, value, _capacity, _nodes
    from Memory import STMChunks as chunks
    import OrderContract
    walk=Walk((SimpleNamespace(method_name='part',relation_kind='part'),),())
    init_state=chunks.empty(1,_capacity(),prior.numel(),device=prior.device,dtype=prior.dtype,
                            nodes=_nodes(),order_caps=f.cs._order_caps())
    state=walk.empty(prior[None],1,state=init_state)
    state=walk.shift(state,prior[None],word=12,index=0,order=1,row=f.cs._order_caps()[0])
    stm=walk.journal.publish(state[0],torch.tensor([512]),torch.tensor([0]),prior[None],torch.tensor([True]))
    state=(stm,*state[1:])
    property_value=torch.full_like(prior,.4)
    state=walk.shift(state,property_value[None],word=13,index=1,order=0,row=0)
    previous=dict(f.cs.mtm.entries)
    state=walk.apply(state,choice(property_value[None],rule_id=OrderContract.rule_id('part')),torch.stack((prior,property_value))[None],0)
    joined=value(state,512)[0]
    torch.testing.assert_close(joined,torch.maximum(prior,property_value))
    changed = f.store.append_idea(joined)
    f.cs.mtm.bind(token, f.store.occurrence_of(changed), kind=None, when=3, value=joined)
    f.cs.mtm.record_link(token, f.store.occurrence_of(changed), None)
    errors = Error()
    from IdentityRows import point
    reports = observe(action, f.cs.mtm, previous, {token})
    assert len(reports) == 1
    assert errors.total(objective='reconstruction') is None
    assert action.readout.grad is None
    remembered = previous[token].events[-1]
    assert remembered.verb_meaning is not None
    error = action.teacher(remembered.before, f.cs.mtm.value_of(token), remembered.verb_meaning)
    assert reports[0]['error'] == float(error.detach())


def test_observed_pair_teaches_the_tied_inverse_on_a_held_out_operand():
    teacher = MeaningAction(4)
    student = MeaningAction(4)
    with torch.no_grad():
        teacher.readout[:, 0] = torch.tensor([.7, -.45])
    verb = torch.tensor([1., 0., 0., 0.])
    before = torch.tensor([.21, .32, .46, .57])
    after = teacher(before, verb).detach()
    held = torch.tensor([.34, .65, .23, .78])
    endpoint = teacher(held, verb).detach()
    from MemoryState import distance
    optimizer = torch.optim.Adam(student.parameters(), lr=.035)
    for _ in range(140):
        loss = student.teacher(before, after, verb)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    for prediction, target in ((student(held, verb), endpoint),
                               (student(endpoint, verb, inverse=True), held)):
        torch.testing.assert_close(prediction, target, atol=.002, rtol=0)
    expected = (distance(student(held, verb), endpoint, held) +
                distance(student(endpoint, verb, inverse=True), held, endpoint)) * .5
    torch.testing.assert_close(student.teacher(held, endpoint, verb), expected)


def test_complete_grammar_householder_temporal_verb_learns_without_solve(monkeypatch):
    from Language import LanguageSpace
    from VerbLearning import observe_temporal_verb
    from test_basicmodel import _populate_test_config

    def _forbid_solve(*args, **kwargs):
        raise AssertionError('temporal verb path must remain solve-free')

    monkeypatch.setattr(torch.linalg, 'solve', _forbid_solve)
    monkeypatch.setattr(torch.linalg, 'solve_ex', _forbid_solve)
    _populate_test_config()

    teacher_model = LanguageSpace.temporal_verb(
        SimpleNamespace(_symbol_space=None, _generate_policy_width=4, parameters=lambda: []), dim=4, reflections=4
    )
    student_model = LanguageSpace.temporal_verb(
        SimpleNamespace(_symbol_space=None, _generate_policy_width=4, parameters=lambda: []), dim=4, reflections=4
    )
    with torch.no_grad():
        teacher_model.gains.copy_(torch.tensor([1.4, 0.7, 1.2, 0.8]))
    # Excite every direction equally, independently of the random basis.
    before = torch.linalg.qr(torch.randn(24, 4), mode='reduced').Q * (24 ** .5)
    after = teacher_model(before).detach()

    # Adam aligns the random reflections before a line search refines the
    # coupled gains and rotations using the same forward and inverse loss.
    warmup = torch.optim.Adam(student_model.parameters(), lr=0.03)
    for _ in range(120):
        observe_temporal_verb(student_model, before, after, optimizer=warmup)
    opt = torch.optim.LBFGS(student_model.parameters(), max_iter=200,
                            line_search_fn='strong_wolfe')

    def objective():
        opt.zero_grad()
        loss = observe_temporal_verb(student_model, before, after)['loss']
        loss.backward()
        return loss

    opt.step(objective)
    out = observe_temporal_verb(student_model, before, after)
    assert float(out['forward_loss']) < 1e-4
    assert float(out['inverse_loss']) < 1e-4
    held = torch.randn(4, 4)
    target = teacher_model(held).detach()
    torch.testing.assert_close(student_model(held), target, atol=5e-2, rtol=0)
    torch.testing.assert_close(student_model.reverse(target), held, atol=5e-2, rtol=0)


def test_model_online_complete_grammar_verb_learning_and_sleep_rehearsal(tmp_path, monkeypatch):
    from Sleep import sleep
    from test_item17_places import model_for

    def _forbid_solve(*args, **kwargs):
        raise AssertionError('online complete.grammar verb learning must remain solve-free')

    monkeypatch.setattr(torch.linalg, 'solve', _forbid_solve)
    monkeypatch.setattr(torch.linalg, 'solve_ex', _forbid_solve)
    model = model_for(tmp_path, monkeypatch)
    try:
        D = int(model.conceptualSpace.nDim)
        # Fixed permutation-plus-scale teacher transformation on conceptual vectors.
        perm = torch.roll(torch.arange(D), 1)
        scale = torch.linspace(0.75, 1.35, D)
        x = torch.randn(24, D)
        y = (x[:, perm] * scale).detach()

        student_verb = model.languageSpace.temporal_verb(dim=D, reflections=min(8, D))
        opt = torch.optim.Adam(student_verb.parameters(), lr=0.04)
        first = model.observe_complete_grammar_verb(x, y, optimizer=opt)
        for _ in range(180):
            latest = model.observe_complete_grammar_verb(x, y, optimizer=opt)
        assert float(latest['forward_loss']) < 0.25 * float(first['forward_loss'])
        assert float(latest['inverse_loss']) < 0.25 * float(first['inverse_loss'])

        # Offline Sleep() can also rehearse recorded temporal verb transitions without altering LTM trust.
        report = sleep(model, verb_steps=5, optimizer=opt)
        assert report['verbs_replayed'] >= 5
    finally:
        model.End()
