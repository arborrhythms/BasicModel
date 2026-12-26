"""Curriculum supervision stays at its declared reader and inverse boundaries."""
from types import SimpleNamespace
import pytest
import torch
from AttentionLesson import supplied_reading
from DerivationReconstruction import reconstruct


def test_supplied_reading_resolves_named_occurrences_and_restores_after_exception():
    """Ported (eleventh pass) from the reading lesson, whose resolution of
    named occurrences the supplied reading shares."""
    model = SimpleNamespace()
    prior = object()
    model._attention_supplied_reading = prior
    with pytest.raises(RuntimeError, match='end lesson'):
        with supplied_reading(model, [[('red', 1), 'blue', ('red', 0)]]) as lesson:
            assert lesson.positions([['red','blue','red']], torch.tensor([[[0,3],[4,8],[9,12]]])) == [[2,1,0]]
            raise RuntimeError('end lesson')
    assert model._attention_supplied_reading is prior


def test_derivation_inverse_recovers_composed_children_and_depends_on_the_root():
    # A four-leaf binary tree with a real invertible arithmetic kernel. Its
    # co-operands include compounds, without adding them to a word dictionary.
    class Language:
        _compose_binary_rules = [SimpleNamespace(relation_kind=None, method_name='compose')]
        def _tree_layer(self, arity):
            return SimpleNamespace(ops=[SimpleNamespace(inverse_kind='residual')])
        def reverse_binary_step(self, parent, op, valid, reference, **kwargs):
            return 2*parent-reference, reference, ~valid
    leaves = torch.tensor([[[1., 0.], [0., 2.], [3., 0.], [0., 4.]]])
    first, second = leaves[:, :2].mean(1), leaves[:, 2:].mean(1)
    root = ((first+second)/2).detach().requires_grad_()
    actions = torch.tensor([[0,-1,0],[0,-1,1],[1,0,-1],[0,-1,2],[0,-1,3],[1,0,-1],[1,0,-1]])
    frames = torch.zeros(7,3,2)
    frames[2] = torch.stack((leaves[0,0],leaves[0,1],first[0]))
    frames[5] = torch.stack((leaves[0,2],leaves[0,3],second[0]))
    frames[6] = torch.stack((first[0],second[0],root.detach()[0]))
    record = SimpleNamespace(word_values=leaves,word_valid=torch.ones(1,4,dtype=torch.bool),
        end_depth=torch.tensor([1]),end_slots=root[:,None],primed=SimpleNamespace())
    program = SimpleNamespace(tree=None,actions=actions,operation_values=frames)
    recovered,bad,defined = reconstruct(Language(),record,[program],lambda b:torch.arange(4))
    torch.testing.assert_close(recovered,leaves)
    assert not bad.any()
    assert defined.all()
    recovered[:,0].sum().backward()
    torch.testing.assert_close(root.grad,torch.full_like(root,4.))
    record.end_slots = (root.detach()+1)[:,None]
    changed,_,_ = reconstruct(Language(),record,[program],lambda b:torch.arange(4))
    assert not torch.equal(changed,leaves)


@pytest.mark.usefixtures('taught_models')
def test_native_training_keeps_one_word_per_read(tmp_path,monkeypatch):
    from test_native_attention_field import _model
    model = _model(tmp_path,monkeypatch)
    # The reading and its rounds are supplied: the words in the text's
    # order, a look while a word is left, each push, then done.
    from reading_fixtures import SourceOrder, take_no_rule
    monkeypatch.setattr(model, '_attention_supplied_reading', SourceOrder(), raising=False)
    take_no_rule(model, monkeypatch)
    try:
        before = model._stm_reducer().chooser.tool_embedding.detach().clone()
        # MTM nominates a form on recurrence (sigma-pi §21, rule 20).
        from nomination_fixtures import nominated_forms
        nominated_forms(model,['red blue','blue red'])
        inputs = model.inputSpace.prepInput(['red blue','blue red'])
        optimizer = model.getOptimizer(lr=.01)
        model.runBatch(train=True,optimizer=optimizer,batchSize=2,batch_override=(inputs,torch.empty(2,0)))
        field = model._last_sentence_field
        assert field['iterations'].tolist() == [2,2]
        for b in range(2):
            # The words are units 0 and 2: the delimiter between them is unit 1.
            assert sorted(int(read['index']) for read in field['reads'] if bool(read['rows'][b])) == [0, 2]
        # Each read is of the rows that took that word at that look.
        assert all(read['rows'].any() for read in field['reads'])
        owned = model._last_understanding.input_reconstruction
        assert torch.isfinite(owned.percepts).all()
        print('readings put back whole:', int((~owned.truncated).sum()), 'of', len(owned.truncated))
        # Restored (nineteenth pass): the reconstruction follows the STM
        # tree's edges, so each reading is put back whole.
        assert not owned.truncated.any()
        # The request's read is attention's own (rule 80).
        owners = model.ownership_gradient_diagnostics(optimizer)['parameters']
        writers = [row['writers'] for row in owners if row['owner']=='attention']
        print(dict(attention_writers=writers,
                   chooser_moved=not torch.equal(model._stm_reducer().chooser.tool_embedding,before)))
    finally:model.End()


def test_lossy_derivation_has_no_inverse_or_search_and_reports_every_coordinate():
    class Language:
        _compose_binary_rules = [SimpleNamespace(relation_kind=None, method_name='compose')]
        def _tree_layer(self, arity):
            return SimpleNamespace(ops=[SimpleNamespace(inverse_kind='search')])
        def reverse_binary_step(self, *args, **kwargs):
            raise AssertionError('the derivation must not search for missing operands')
    words = torch.tensor([[[1., 2.], [3., 4.]]])
    record = SimpleNamespace(word_values=words, word_valid=torch.ones(1,2,dtype=torch.bool),
        end_depth=torch.tensor([1]), end_slots=torch.ones(1,1,2))
    program = SimpleNamespace(tree=None,actions=torch.tensor([[0,-1,0],[0,-1,1],[1,0,-1]]),
        operation_values=torch.stack((torch.zeros(3,2),torch.zeros(3,2),
            torch.stack((words[0,0],words[0,1],torch.ones(2))))))
    recovered, missing, defined = reconstruct(Language(),record,[program],lambda b:torch.arange(2))
    assert missing.all() and not defined.any() and not recovered.any()


def test_partial_product_inverse_keeps_defined_coordinates_and_root_gradient():
    class Language:
        _compose_binary_rules = [SimpleNamespace(relation_kind=None, method_name='compose')]
        def _tree_layer(self, arity):
            return SimpleNamespace(ops=[SimpleNamespace(inverse_kind='product')])
        def reverse_binary_step(self, parent, op, valid, reference, **kwargs):
            # The existing native dispatcher reports this row unavailable,
            # although division still recovers the nonzero coordinates.
            good = reference.abs() > 1e-8
            return torch.where(good,parent/torch.where(good,reference,1.),0.), reference, ~good.all(-1)
    words = torch.tensor([[[2., 7.], [3., 0.]]])
    root = torch.tensor([[[6., 0.]]],requires_grad=True)
    record = SimpleNamespace(word_values=words,word_valid=torch.ones(1,2,dtype=torch.bool),
        end_depth=torch.tensor([1]),end_slots=root,primed=SimpleNamespace())
    frames=torch.zeros(3,3,2);frames[2,:2]=words[0]
    program=SimpleNamespace(tree=None,actions=torch.tensor([[0,-1,0],[0,-1,1],[1,0,-1]]),operation_values=frames)
    recovered,missing,defined=reconstruct(Language(),record,[program],lambda b:torch.arange(2))
    assert defined.tolist()==[[[True,False],[True,True]]]
    assert missing.tolist()==[[True,False]]
    recovered[defined].sum().backward()
    torch.testing.assert_close(root.grad,torch.tensor([[[1/3,0.]]]))


@pytest.mark.usefixtures('taught_models')
@pytest.mark.parametrize('known', [False, True], ids=['objectless-words', 'admitted-objects'])
def test_native_four_word_inverse_follows_composed_children_without_free_decoder(tmp_path,monkeypatch,known):
    from test_native_attention_field import _model
    from test_reverse_traversal import _select_completed_binary_path
    from attention_field_gates import words_from_leaves
    model = _model(tmp_path,monkeypatch)
    # The reading and its rounds are supplied: the words in the text's
    # order, each pushed, and a binary rule wherever one is offered.
    from reading_fixtures import SourceOrder, take_binary_rules
    monkeypatch.setattr(model, '_attention_supplied_reading', SourceOrder(), raising=False)
    take_binary_rules(model, monkeypatch)
    _select_completed_binary_path(model)
    try:
        texts=['red blue green gold','gold green blue red']
        if known:
            from test_definition_rows import admit
            for form in texts[0].split():
                assert admit(model, form) is not None
        else:
            # MTM nominates a form on recurrence (sigma-pi §21, rule 20); a
            # word with no object stands for itself when read.
            from nomination_fixtures import nominated_forms
            nominated_forms(model, texts)
        from reading_fixtures import capture_readings
        with capture_readings(model) as programs, torch.no_grad():
            model.runBatch(train=False,batchSize=2,batch_override=(model.inputSpace.prepInput(texts),torch.empty(2,0)))
        record=model._last_sentence_understanding
        # The derivation inverse is now an explicit audit, outside reconstruction.
        recovered, unavailable, defined = reconstruct(model.attention.control, record, programs[0],
            lambda b: model._sentence_leaf_positions(record, b))
        # A delimiter is no leaf: the leaves are the units that are words.
        words = model.inputSpace._word_active_mask & ~model.perceptualSpace._forward_input['unit_delimiters']
        columns = words[0].nonzero().flatten()
        assert torch.equal(words[1].nonzero().flatten(), columns) and len(columns) == 4
        recovered = recovered[:, columns.to(recovered.device)]
        result=[' '.join(row) for row in words_from_leaves(recovered,torch.tensor([4,4]),record.primed)]
        assert result==texts
        assert not unavailable.any()
        ops = model.attention.control._tree_layer(2).ops
        kernel = next(getattr(op, 'gl', op) for op in ops
                      if getattr(getattr(op, 'gl', op), 'percept_band', None) is not None)
        # Admitted objects are evaluated after the word tree, and a word
        # with no object is read as itself. The inverse retains the word's
        # form presence in either case.
        target = record.word_values[:, columns.to(record.word_values.device)]
        if not known:
            owner = model._concept_owner()
            ids = [[owner.interpret.word_for_form(w) for w in text.split()] for text in texts]
            assert all(word is not None and owner.interpret.referent(word) is None for row in ids for word in row)
        torch.testing.assert_close(kernel.content_operand(recovered),
            kernel.content_operand(target), atol=1e-5, rtol=1e-5)
    finally:model.End()


def test_supplied_text_reader_preserves_shared_work_spent_during_sentence_scoring(tmp_path,monkeypatch):
    from test_native_attention_field import _model
    from attention_curriculum_gates import present
    model = _model(tmp_path,monkeypatch)
    from reading_fixtures import read_in_source_order
    read_in_source_order(model, monkeypatch)
    stage = dict(fields=['red','blue'],prompts=['which word ?']*2,targets=['red','blue'])
    try:
        # The single reader gets the remaining shared presentation budget.
        # Spend one unit before it opens and verify the debit survives scoring.
        from QueryWork import QueryWorkBudget
        from Attention import SentenceReading
        limits = []
        init = SentenceReading.__init__
        def opened(self, *args, **kwargs):
            init(self, *args, **kwargs)
            limits.append(self.limit.clone())
        monkeypatch.setattr(SentenceReading, '__init__', opened)
        size = QueryWorkBudget.size_for_presentation
        def reserve(self, per_sentence, sentences):
            size(self, per_sentence, sentences)
            self.require('bracket')
        monkeypatch.setattr(QueryWorkBudget, 'size_for_presentation', reserve)
        trained = present(model,stage,train=True,optimizer=model.getOptimizer(lr=.003))
        assert len(trained['bracket_meter']) == 2
        assert all(row['bracket'] == 1 for row in trained['bracket_meter'])
        assert limits and all(bool((limit <= model.attention_budget - 1).all()) for limit in limits)
        for meter in model._attention_meters:
            assert meter.spent == sum(meter.counts.values())
            assert meter.spent + meter.remaining == model.attention_budget
        evaluated = present(model,stage)
        assert evaluated['answer_readbacks'] is not None
        assert len(evaluated['answer_readbacks']) == 2
        assert all(isinstance(value,str) for value in evaluated['answer_readbacks'])
    finally:model.End()


@pytest.mark.usefixtures('taught_models')
def test_curriculum_gate_counts_one_word_only_for_active_rows(tmp_path,monkeypatch):
    from test_native_attention_field import _model
    from test_reverse_traversal import _select_completed_binary_path
    from attention_curriculum_gates import present
    # Repeated lift prevented the second word from reaching the field.
    model = _model(tmp_path, monkeypatch, rules='look enqueue symbolize interpret surface')
    # The reading and its rounds are supplied: the words in the text's
    # order, each pushed, and a binary rule wherever one is offered.
    from reading_fixtures import SourceOrder, take_binary_rules
    monkeypatch.setattr(model, '_attention_supplied_reading', SourceOrder(), raising=False)
    take_binary_rules(model, monkeypatch)
    _select_completed_binary_path(model)
    try:
        # MTM nominates a form on recurrence (sigma-pi §21, rule 20).
        from nomination_fixtures import nominated_forms
        nominated_forms(model,['red','blue green'])
        result = present(model,dict(fields=['red','blue green']))
        assert result['readbacks'] == ['red','blue green']
        assert result['iterations'] == [1,2]
        assert result['reads'][-1]['supported_words'] == [0,1]
        assert result['passed']
    finally:model.End()


@pytest.mark.usefixtures('taught_models')
def test_order_lesson_gate_reports_list_inverse_separately(tmp_path,monkeypatch):
    from test_native_attention_field import _model
    import attention_curriculum_gates as curriculum
    model=_model(tmp_path,monkeypatch)
    # The reading and its rounds are supplied; no rule is taken.
    from reading_fixtures import SourceOrder, take_no_rule
    monkeypatch.setattr(model, '_attention_supplied_reading', SourceOrder(), raising=False)
    take_no_rule(model, monkeypatch)
    # Corrupt only the reported list decoder, not the native reads or cost.
    monkeypatch.setattr(curriculum,'words_from_field',
        lambda surface,where,orders:[['<unrecovered>']*len(order) for order in orders])
    try:
        # MTM nominates a form on recurrence (sigma-pi §21, rule 20).
        from nomination_fixtures import nominated_sentences; nominated_sentences(model, ['red blue','blue red'])
        result=curriculum.present(model,dict(fields=['red blue','blue red'],lesson=True))
        # The words are units 0 and 2: the delimiter between them is unit 1.
        assert result['orders']==[[0,2],[0,2]]
        assert result['read_gate_passed']
        assert result['passed'] == (result['answer_exact'] == len(result['orders']))
        assert not result['reconstruction_passed'] and result['exact_readbacks']==0
    finally:model.End()


def test_prompt_need_reaches_existing_input_without_an_answer_or_action_target(tmp_path,monkeypatch):
    from test_native_attention_field import _model
    from AttentionLesson import prompt_need
    model = _model(tmp_path,monkeypatch)
    width = model.conceptualSpace.stm.concept_dim
    like = model.conceptualSpace.stm._buffer
    try:
        # Ported (eleventh pass): the context that read the need is gone
        # (rule 80); the need is encoded from the question's words alone.
        with prompt_need(model,['the second word','the middle phrase']) as need:
            assert need.shape[-1] == width and need.dtype == like.dtype
            assert not torch.equal(need[0],need[1])
            assert getattr(model,'_attention_part_lesson',None) is None
        assert model._attention_prompt_need is None
    finally:model.End()
