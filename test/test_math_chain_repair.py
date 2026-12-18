"""October 8 repair contracts; no arithmetic executor or seeded learner."""
from Memory import Ideas
from dataclasses import replace
from generation_fixtures import undeclared_arguments
from types import SimpleNamespace

import pytest
import torch
import ThoughtStream


@pytest.mark.parametrize('sigma_pi', (False, True), ids=('linear', 'sigma_pi'))
def test_interpret_calls_bind_and_bare_forward_choices_share_the_chooser(sigma_pi):
    from Interpret import InterpretLayer
    from Language import MLPTransformChooser
    from chooser_fixtures import head_weight, module_weights, step_reached
    owner = SimpleNamespace(bind=lambda value, **kw: InterpretLayer.bind(None, value, **kw))
    value = torch.randn(8, 1, 4).tanh()
    arguments = dict(identity=torch.full((8, 1), 19, dtype=torch.long),
        scope=torch.zeros(8, 1, dtype=torch.long),
        candidate_ids=torch.full((8, 1, 1), 31, dtype=torch.long),
        candidate_values=torch.randn(8, 1, 1, 4),
        candidate_relations=torch.zeros(8, 1, 1, dtype=torch.bool),
        available=torch.ones(8, 1, 1, dtype=torch.bool), associations=torch.empty(0, 2, dtype=torch.long),
        mode=None, active=torch.ones(8, 1, dtype=torch.bool))
    options = InterpretLayer.forward(owner, value, binding=arguments)
    assert [int(item[1][0, 0]) for item in options] == [31, -1, 0, 19]
    assert [bool(item[3][0, 0]) for item in options] == [True, True, True, False]
    chooser = MLPTransformChooser(d_model=4, n_copy=1, n_op=1, binding_choices=True, sigma_pi=sigma_pi)
    context = torch.cat((torch.stack((value, -value), 2), value.new_zeros(8, 1, 2, 4)), -1)

    def cost():
        _, scores = chooser.score_unary(value, value[:, :, None].expand(-1, -1, 2, -1),
                                        op_indices=torch.zeros(2, dtype=torch.long), reference_ctx=context)
        probability = scores.softmax(-1)[..., 1]
        return scores, probability, -probability.log().mean()

    scores, probability, loss = cost()
    assert bool(((probability > .49) & (probability < .51)).all())
    loss.backward()
    if sigma_pi:
        # The two choices differ only by the reference choice, whose
        # Sigma/Pi stack starts at zero, and the head's top starts at zero:
        # on a fresh chooser this cost reaches nothing. Another cost on
        # the scores reaches the head's top; one step on it, and the
        # choice's cost reaches the reference choice.
        assert not any(bool(p.grad.ne(0).any()) for p in chooser.parameters() if p.grad is not None)
        chooser.zero_grad(set_to_none=True)
        cost()[0].mean().backward()
        head = head_weight(chooser)
        assert head.grad is not None and bool(head.grad.ne(0).any())
        step_reached(chooser)
        cost()[2].backward()
    grads = [p.grad for p in module_weights(chooser.reference_choice) if p.grad is not None]
    assert grads and sum(float(g.norm()) for g in grads) > 0
    # Same backward lookup, with no declared surface class of any kind.
    found = InterpretLayer.forward(owner, value, binding=dict(arguments,
        associations=torch.tensor([[19, 31]])))
    assert len(found) == len(options)
    assert all(torch.equal(a[3], b[3]) for a, b in zip(found, options))
    assert all(bool(item[4].all()) for item in found)
    assert not any(bool(item[4].any()) for item in options)
    definite = InterpretLayer.forward(owner, value, binding=dict(arguments, mode='bind', available=torch.zeros_like(arguments['available'])))
    assert [int(item[1][0,0]) for item in definite if bool(item[3][0,0])] == [0]
    minted = InterpretLayer.forward(owner, value, binding=dict(arguments, mode='mint'))
    assert [int(item[1][0,0]) for item in minted if bool(item[3][0,0])] == [-1]


def test_driver_batch_groups_share_constructed_priming_without_broadcast():
    from MathChainTraining import document_batches
    from math_chain_corpus import MathChainCorpus,flatten
    from test_priming_energy import _chain_cs
    cs,_,_=_chain_cs(batch_size=8)
    _,_,addresses=flatten(MathChainCorpus().presentation()['train'],supplied=False)
    sizes=[len(rows) for rows,end in document_batches(addresses,8) if end]
    assert {2,3,8}.issubset(sizes)
    cs.prime_seen(torch.tensor([[3]]))
    pointer=cs._expected_knowing.data_ptr()
    for batch in sizes:
        cs._expected_knowing.zero_()
        weights=cs.priming_weights(batch=batch)
        assert weights.shape==(batch,cs._priming_dim()) and weights.eq(1).all()
        assert cs._expected_knowing.data_ptr()==pointer
        cs.prime_seen(torch.arange(batch)[:,None]+8)
        assert cs.priming_weights(batch=batch).eq(1).all()
        cs._expected_knowing[torch.arange(batch),torch.arange(batch)+8,0]=.5
        weights=cs.priming_weights(batch=batch)
        for row in range(batch):
            assert weights[row,row+8]==1.5
            assert all(weights[other,row+8]==1 for other in range(batch) if other!=row)
    with pytest.raises(RuntimeError,match='capacity'):
        cs.priming_weights(batch=9)


def test_unfold_reads_the_readers_priming_row():
    from MemoryIndex import unfold_idea
    language = undeclared_arguments(SimpleNamespace(_generate_binary_ops=(), _generate_unary_ops=(), generate_policy_logits=lambda point,features=None: point.new_zeros(1, 1)))
    basis = torch.eye(3)
    weights = torch.tensor([[2., 1., 1.], [1., 2., 1.]])
    for row in range(2):
        result = unfold_idea(language, basis, basis[row], 4, activation=lambda: weights, stream=row)
        assert result['codes'] == (row,) and result['complete']
        assert not unfold_idea(language, basis, basis[1-row], 4,
                               activation=lambda: weights, stream=row)['complete']
    with pytest.raises(ValueError, match='stream'):
        unfold_idea(language, basis, basis[0], 4, activation=lambda: weights, stream=2)


@pytest.mark.parametrize('forward_first', [True, False])
def test_pending_relation_fills_in_place_in_both_arrival_orders(forward_first):
    from Meaning import ConceptualMeaning
    from ThoughtReferences import with_slots, bindings, open_slots
    from test_clause_storage import clause_store
    store, _ = clause_store()
    from part_fixtures import symbol
    word = symbol(store, torch.eye(4)[0], types=('word',))
    meaning = with_slots(ConceptualMeaning.from_description(torch.eye(4)[0]),
        (('referent', 0),), pair=(1., 0.))
    data = dict(meaning.bindings, _forward_references=((0, word),))
    meaning = replace(meaning, bindings=data)
    premise = replace(meaning, role_refs=(('sym', 1), None, None),
        bindings=dict(data, _equality=True))
    if not forward_first:
        arrival = store.append_meaning(premise,   evidence=(1.,0.))
    row = store.append_meaning(meaning,   evidence=(1.,0.))
    address = store.occurrence_of(row)
    raw = store.raw_meaning_of(row)
    referent, trust = store.referent[row].clone(), store.trust[row].clone()
    if forward_first:
        assert ('referent', 0) in open_slots(store.meaning_of(row))
        assert store._forward_addresses((word,)) == {address}
        # Loading invalidates only derived postings. The later occurrence is
        # evidence for the working read, never a rewrite of the earlier row.
        store.load_state_dict(store.state_dict())
        arrival = store.append_meaning(premise,   evidence=(1.,0.))
    # This direct storage fixture supplies the kept bind explicitly. Equality
    # rows alone stopped being a binder at §10.4; source rows stay immutable.
    pool = store._concept_owner().mtm
    pool.open(address, kind=None, when=0, value=meaning.roles[0], reading=word)
    pool.bind(address, store.occurrence_of(arrival), kind=1, when=1,
              value=store._concept_point(1), reading=word)
    resolved = store.meaning_of(row)
    assert ('referent', 0) not in open_slots(resolved)
    assert not bindings(resolved).get('_forward_references')
    assert resolved.role_refs[0] == ('sym', 1)
    assert store.occurrence_of(row) == address
    torch.testing.assert_close(store.referent[row], referent, rtol=0, atol=0)
    torch.testing.assert_close(store.trust[row], trust, rtol=0, atol=0)
    assert store.raw_meaning_of(row).metadata() == raw.metadata()
    torch.testing.assert_close(store.raw_meaning_of(row).roles, raw.roles, rtol=0, atol=0)


def test_configured_store_still_raises_when_full():
    from Memory import LTM0
    store = Ideas(4, capacity=1, relation_capacity=8192, address_domain='stm-v1', working=True)
    store.append_idea(torch.ones(4))
    with pytest.raises(OverflowError, match='capacity exhausted'):
        store.append_idea(torch.zeros(4))


def test_proposal_menu_never_offers_taxonomy_with_occurrence_operands():
    from test_normal_thought_controller import _catalog_world
    model, registry, _, part, whole = _catalog_world()
    from Queries import _existing_row
    from IntensionProcess import extend_row
    request = registry.form('part', part, whole)
    bad = replace(request, role_refs=(('ltm', 'example', part[1]),
                                      request.role_refs[1], ('ltm', 'example', whole[1])))
    # A geometric comparison can consume descriptions. An occurrence with
    # the same number as a symbol must never become a graph seed.
    cs = model.conceptualSpace
    for ref in (bad.role_refs[0], bad.role_refs[2]):
        with pytest.raises((ValueError, TypeError)):
            _existing_row(cs, ref)
    for ref in (part, whole):
        row = _existing_row(cs, ref)
        assert extend_row(cs, row)[row, 0, 0, 0] > 0
    for source in (bad, request):
        menu = registry.controller_candidates(source, source, source)
        assert any(item.semantic_id == 'part' for item in menu)
    # part holds a taxonomy grant since c4d0098c3b (a stated edge bounds the
    # geometric read), but it reads the taxonomy only between two symbols:
    # an occurrence operand never reaches it.
    from types import SimpleNamespace
    from ThoughtFaces import part as part_face
    def forbidden(*args, **kwargs):
        raise AssertionError('an occurrence operand reached the taxonomy')
    context = SimpleNamespace(operand_references=(('argin1', bad.role_refs[0]), ('argin2', bad.role_refs[2])),
        ltm=None, taxonomy=SimpleNamespace(evidence=forbidden), conceptual_space=None, work=None,
        max_records=8, max_nodes=8, max_steps=8, max_expansions=8)
    left = torch.tensor([1., 0., 1., 0.])
    part_face(context, {'argin1': left, 'argin2': torch.ones(4)})


def test_answer_rendering_does_not_reopen_a_completed_closing():
    from test_normal_thought_controller import _catalog_world
    from Understanding import SentenceEndState
    from meaning_fixtures import unsupported as question
    model, registry, _, part, whole = _catalog_world()
    source = question(registry.form('part', part, whole), (('evidence', -1),))
    field = SentenceEndState(source, query=source, thought_completed=True)
    assert ThoughtStream.resolve_fields(model, (field,)) == ()
    assert field.detached().thought_completed


def test_past_recall_row_with_empty_current_state_has_boundary_permission():
    from types import SimpleNamespace
    from Models import BasicModel
    from Understanding import SentenceEndState
    from What import WhatQuestion
    from test_normal_thought_controller import _catalog_world
    from meaning_fixtures import unsupported as question

    model, registry, _, part, whole = _catalog_world()
    valid = question(registry.form('part', part, whole), ())
    recalled = SentenceEndState(valid, query=valid)
    model._recall_sentence_history(batch=1)[0] = [recalled]
    understanding = SimpleNamespace(sentence_states=(None,))
    questions = (WhatQuestion.past(0, -1),)
    assert BasicModel._completed_query_rows(understanding) == ()
    permitted = model._resolved_query_rows(understanding, questions)
    assert permitted == (0,)
    with model._query_boundary_scope(permitted):
        selected = ThoughtStream.resolve_fields(model, (recalled,), work_budget=16)
    assert [row for row, _ in selected] == [0]


def test_later_binding_cannot_fill_from_an_absent_role():
    from Meaning import ConceptualMeaning
    from ThoughtReferences import fill, open_slots
    from meaning_fixtures import unsupported as question
    source=question(ConceptualMeaning(torch.ones(3,4),torch.ones(3,dtype=torch.bool)),
                    (('referent',2),))
    supplied=ConceptualMeaning.from_description(torch.ones(4))
    result=fill(source,dict(meaning=supplied,support_true=1.,support_false=0.))
    assert ('referent',2) in open_slots(result)
    assert result.role_refs[2] is None


def test_ltm_capacity_takes_precedence_over_truth_view_capacity(tmp_path):
    from test_math_chain import ROOT, build_model
    config = tmp_path/'capacity.xml'
    config.write_text((ROOT/'data/MM_math_chain.xml').read_text()
        .replace('<ltmCapacity>131072</ltmCapacity>', '<ltmCapacity>128</ltmCapacity>')
        .replace('<truthMaxEntries>65536</truthMaxEntries>', '<truthMaxEntries>7</truthMaxEntries>'))
    model = build_model(config)
    try:
        assert model.symbolSpace.ltm_store.capacity == 128
        assert model.symbolSpace.truth_layer.truths.shape[0] == 7
    finally:
        model.End()


def test_ordinary_driver_two_three_eight_stream_groups_after_single_write(tmp_path, eager_reading):
    from math_chain_corpus import MathChainCorpus, flatten
    from MathChainTraining import present
    from test_math_chain import ROOT, build_model
    config = tmp_path/'groups.xml'
    config.write_text((ROOT/'data/MM_math_chain.xml').read_text()
        .replace('<ltmCapacity>131072</ltmCapacity>', '<ltmCapacity>8192</ltmCapacity>')
        .replace('<attentionBudget>32</attentionBudget>', '<attentionBudget>0</attentionBudget>'))
    model = build_model(config)
    data = model.inputSpace.data
    corpus = MathChainCorpus()
    # These are the real tail groups (10 mod 8 and 11 mod 8) and a full
    # counting group, retaining their real sentence lengths and driver.
    docs = corpus.presentation()['train']
    groups = ((corpus.counting()[0],),
              tuple(doc for doc in docs if doc.pair is not None and doc.pair[1] == 3)[8:],
              tuple(doc for doc in docs if doc.pair is not None and doc.pair[1] == 0)[8:],
              corpus.counting()[::2][:8])
    assert tuple(map(len, groups)) == (1, 2, 3, 8)
    observed = []
    def after(model, split, rows, result):
        batch = len(rows)
        weights = model._concept_owner().priming_weights(batch=batch)
        assert weights is None or weights.shape[0] == batch
        observed.append(batch)
    try:
        for group in groups:
            texts, labels, addresses = flatten(group, supplied=False)
            data.train_input, data.train_output = texts, [torch.zeros(1) for _ in texts]
            data.text_answers['train'] = labels
            data.source_addresses['train'] = [dict(value, split='train') for value in addresses]
            assert present(model, split='train', after_batch=after)['sentences'] == len(texts)
        assert tuple(dict.fromkeys(observed)) == (1, 2, 3, 8)
    finally:
        model.End()
        model.symbolSpace.soft_reset()
