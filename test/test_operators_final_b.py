"""Repair certificates: polarity, one forward snapshot, bounded affine reads."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch


def test_one_signless_form_per_word_and_two_independent_recovered_lanes():
    from Language import LanguageSpace, DisjunctionLayer
    from Interpret import activate_code
    from DecompositionChooser import DecompositionChooser
    op = DisjunctionLayer(); op.meaning_layout = (2, 6)
    codes = torch.tensor([[[1., 0., 1., 0., 0., 0.], [0., 1., 0., 1., 0., 0.]]])
    left_input = activate_code(codes[:, 0], torch.ones(1), 2, evidence=torch.tensor([[.7, .8]]))
    right_input = activate_code(codes[:, 1], torch.ones(1), 2, evidence=torch.tensor([[.3, .9]]))
    parent = op.compose(left_input, right_input)
    flag = torch.zeros(1, dtype=torch.bool)
    left, right, ready, details = LanguageSpace._bounded_binary_reconstruction(
        op, parent, torch.zeros_like(parent), flag, flag, codes,
        torch.ones(1, 2, dtype=torch.bool), 2, chooser=DecompositionChooser(), return_details=True)
    assert ready.all() and details['left_indices'].shape == (1, 2)
    torch.testing.assert_close(op.compose(left, right), parent, rtol=0, atol=0)
    assert details['pair_residual'].min() == 0


def test_unknown_alias_does_not_destroy_single_symbol_stop():
    from Language import LanguageSpace, DisjunctionLayer
    op = DisjunctionLayer(); op.meaning_layout = (2, 6)
    code = torch.tensor([[1., 0., 0., 0., 0., 0.]])
    eligible = LanguageSpace.decoder_eligibility(code, [code], [code], torch.ones(1, 2, dtype=torch.bool),
        [op], code[:, None], torch.ones(1, 1, dtype=torch.bool))
    assert eligible[0, -1]


@pytest.mark.parametrize('pair', [(1., 0.), (0., 1.), (1., 1.), (0., 0.), (.7, .8)])
def test_readback_identifies_form_independently_of_both_evidence_lanes(pair):
    from SentenceUnderstanding import readback_scores
    from Interpret import activate_code
    codes = torch.tensor([[[1., 0., 1., 0., 0., 0.], [0., 1., 0., 1., 0., 0.]]])
    leaf = activate_code(codes[:, 0], torch.ones(1), 2, evidence=torch.tensor([pair]))
    scores = readback_scores(leaf, codes, torch.ones(1, 2), meaning_start=2)
    assert scores.argmax(-1).item() == 0 and scores.shape == (1, 2)


def test_reader_block_scales_are_shared_and_preserve_additivity():
    from SentenceUnderstanding import PrimedSymbols, SentenceUnderstanding
    codes = torch.tensor([[[4., 0., 2., 0., 0., 0.], [0., 3., 0., 2., 0., 0.]],
                          [[4., 0., 2., 0., 0., 0.], [0., 3., 0., 2., 0., 0.]]])
    bank = PrimedSymbols(torch.tensor([[0,1],[0,1]]), codes, torch.ones(2,2)*2,
        torch.ones(2,2,dtype=torch.bool), torch.ones(2,2,1,dtype=torch.long),
        torch.ones(2,2,1,dtype=torch.bool), meaning_start=2, normalize_reader=True)
    a, b = codes[:,0], codes[:,1]
    torch.testing.assert_close(bank.reader_value((a+b)/2), (bank.reader_value(a)+bank.reader_value(b))/2)
    assert bank.reader_value(a)[:,:2].norm(dim=-1).max() <= 1
    assert bank.reader_value(a)[:,2:].norm(dim=-1).max() <= 1
    assert torch.equal(bank.reader_value(a)[:,:2], bank.reader_value(a*torch.tensor([1.,1.,100.,100.,100.,100.]))[:,:2])


def test_prediction_has_neutral_one_and_desire_is_a_separate_channel():
    from test_review13_subspaces import fixture
    owner,*_=fixture(batch_size=2)
    owner._expected_knowing[:,:4]=torch.tensor([[[0.,0.],[1.,.2],[.3,.5],[0.,.1]],
                                             [[0.,0.],[.2,1.],[.5,.3],[.1,0.]]])
    got=owner.relevance_weights(batch=2)
    torch.testing.assert_close(got[:,:4],torch.tensor([[1.,2.,1.5,1.1],[1.,2.,1.5,1.1]]))
    assert not got.requires_grad
    before=owner._expected_knowing.clone()
    owner.prime_desire(torch.tensor([[1],[2]]),valence=-3.)
    after=owner.relevance_weights(batch=2)
    assert after[0,1]==0 and after[1,2]==0 and after[0,2]==got[0,2]
    assert torch.equal(before,owner._expected_knowing)


def forced_prefix_certificate():
    """No training: the frozen 2c fixture, two readings, B and C enabled."""
    from Models import BasicModel
    from Language import OperationSelectionLayer, LanguageSpace
    from test_mm_xor import _fresh_model
    from MereologicalCodes import MereologicalCodes
    path = Path(__file__).resolve().parents[1] / 'test/fixtures/2026-10-06-operators-round2c/disjunction-initial-rng.pt'
    original_forward = OperationSelectionLayer.forward
    original_round = OperationSelectionLayer.choose_look
    commit, begin = BasicModel._commit_sentence, MereologicalCodes.begin_forward
    reads, snapshots = [], []
    def snapshot(derived):
        snapshots.append(id(derived))
        return begin(derived)
    def disjunction(module, x, **kw):
        refs=kw.get('reference_data')
        binary=tuple(range(module.r_reduce)) if refs is None else refs['binary_ops']
        unary=tuple(range(module.r_apply)) if refs is None else refs['unary_ops']
        stop=(x.shape[1]-1)*len(binary)+x.shape[1]*len(unary)
        depth=kw.get('depth',torch.full((len(x),),x.shape[1]))
        from operation_fixtures import selected_action
        with selected_action(module, torch.where(depth>1,binary.index(1),stop)):
            return original_forward(module,x,**kw)
    ruled = {}
    def pushed(module, key, can_attend, **options):
        # The certificate prescribes a completed reading of both words:
        # each word a look takes is pushed at the round after it.
        from reading_fixtures import push_action, pushing
        push = pushing(module, options, can_attend)
        given = options.get('replay_action')
        given = torch.full_like(can_attend, -1, dtype=torch.long) if given is None else given
        # With both words on the tree the round takes the rule it is
        # offered (the grammar's one, disjunction) once, then done.
        rules = options.get('rules')
        looks = 2 + len(module.fragment_kinds)
        took = ruled.get('took')
        took = torch.zeros_like(can_attend) if took is None or took.shape != can_attend.shape else took & ~can_attend
        names = [getattr(getattr(op, 'gl', op), 'rule_name', '') for op in module.ops]
        column = names.index('disjunction')
        taking = torch.zeros_like(can_attend) if rules is None else rules[:, column] & ~can_attend & ~push & ~took
        ruled['took'] = took | taking
        rule = torch.where(taking, looks + column, -1)
        supplied = torch.where(push, push_action(module, options),
                               torch.where(can_attend, 0, torch.where(rule >= 0, rule, 1)))
        options['replay_action'] = torch.where(given < 0, supplied, given)
        return original_round(module, key, can_attend, **options)
    def capture(m,state,sid,active,*args):
        texts,unavailable=m.reconstruct_grammar_sentence(state,sid,active)
        bank=m._sentence_primed_bank; root=state[1][6][:,sid]
        op=next(getattr(op,'gl',op) for op in m._stm_reducer().ops
                if getattr(getattr(op,'gl',op),'rule_name','')=='disjunction')
        flag=torch.zeros(len(root),dtype=torch.bool)
        left,right,valid=LanguageSpace._bounded_binary_reconstruction(op,root,
            torch.zeros_like(root),flag,flag,bank.codes,bank.valid,16)
        registry=m._sentence_cost_registry
        def charge(name):
            term=registry._terms[name]
            return registry._value(term)*term['weight']*term.get('multiplier',1.)
        content=sum(charge('reconstruction_order_zero.'+band) for band in ('pyramid',))
        percept=charge('reconstruction.free_percept')
        reads.append(dict(texts=texts, unavailable=unavailable.tolist(),
            residual=(op.compose(left,right)-root).square().sum(-1).tolist(),
            R=m._last_sentence_credit['components'][:,0,0].tolist(),
            content_cost=content.detach().tolist(),
            percept_cost=percept.detach().tolist(),
            leaf_cost=(content+percept).detach().tolist(),
            production_cost=(charge('operator.answer_length')+charge('compose.load')).detach().tolist(),
            byte_identity=m._last_decoder_byte_identity.detach().tolist(),
            actions=m._attention_words.actions.tolist(),
            meaning_norm=bank.codes[...,104:].norm().item(),
            form_snapshot=id(m._concept_owner().similarity_codebook.mereology._forms)))
        return commit(m,state,sid,active,*args)
    # The cut is taught before the certificate's patches: its teaching
    # model is not the certificate's.
    from taught_cut import install, taught_cut
    cut = taught_cut()
    with torch.random.fork_rng(), patch.object(OperationSelectionLayer,'forward',disjunction), \
         patch.object(OperationSelectionLayer,'choose_look',pushed), \
         patch.object(BasicModel,'_commit_sentence',capture), \
         patch.object(MereologicalCodes,'begin_forward',snapshot):
        torch.set_rng_state(torch.load(path, weights_only=True))
        model,_,data=_fresh_model('data/XOR_grammar.xml')
        try:
            from reading_fixtures import SourceOrder
            # The words are read in their order (a supplied reading), cut
            # by the taught cut: an untaught model reads a row as one word.
            install(model, cut)
            model._attention_supplied_reading = SourceOrder()
            derived=model._concept_owner().similarity_codebook.mereology
            assert derived.context_width == 128
            raw,target=next(iter(data.data_loader(split='test',num_streams=4)))
            batch=model.inputSpace.prepInput(raw),model.outputSpace.prepOutput(target)
            inputs=[model._bytes_to_text(x).rstrip(chr(0)) for x in raw]
            # MTM nominates the words on their concept_mint_count-th reading
            # (sigma-pi §21, rule 20). The readings before it find no word;
            # the certificate's two readings are that one and the next.
            for _ in range(model._concept_owner().concept_mint_count-1):
                with torch.no_grad():
                    model.runBatch(train=False,optimizer=None,batchSize=4,split='test',batch_override=batch)
            reads.clear(); snapshots.clear()
            for _ in range(2):
                with torch.no_grad():
                    model.runBatch(train=False,optimizer=None,batchSize=4,split='test',batch_override=batch)
            for read in reads:
                read['multisets']=sum(sorted(a.split())==sorted(b.split()) for a,b in zip(inputs,read['texts']))
            from collections import Counter
            return dict(reads=reads, snapshots=len(snapshots), snapshot_counts=sorted(Counter(snapshots).values()), inputs=inputs)
        finally:
            model.End();model.symbolSpace.soft_reset()


def test_forced_not_and_or_descend_and_snapshot_certificate(eager_reading):
    report = forced_prefix_certificate()
    assert report['snapshot_counts'] == [2, 2]
    assert len(report['reads']) == 2
    assert report['reads'][1]['meaning_norm'] > 0
    for read in report['reads']:
        # The words' meanings are order-zero concepts, read at tanh of their
        # columns (sigma-pi §21, rules 3, 8 and 54), not at exact ones: the
        # reconstruction closes to float32 rounding, not to an exact zero.
        assert read['multisets'] == 4 and max(read['residual']) < 1e-12
        # Distinct negative meanings can be erased by disjunction's meet.
        # Exact report spelling cannot waive either native field loss.
        # Both fields, plus the forecast residual, make the reading cost.
        torch.testing.assert_close(torch.tensor(read['R']), torch.tensor(read['leaf_cost']) + torch.tensor(read['production_cost']))
        assert all(0 <= value <= 1 for value in read['byte_identity'])
    assert all(value >= 0 for value in report['reads'][0]['content_cost'])
    assert report['reads'][1]['content_cost'][2] > 0


def test_both_training_trials_share_bootstrap_snapshot(monkeypatch, tmp_path, eager_reading):
    from test_mm_xor import _fresh_model
    from reading_fixtures import read_in_source_order
    model, _, data = _fresh_model('data/XOR_grammar.xml')
    try:
        # The compared snapshot needs word witnesses in both trials.
        read_in_source_order(model, monkeypatch)
        derived = model._concept_owner().similarity_codebook.mereology
        snapshots, costs, calls = [], [], []
        path_cost = model._sentence_path_cost
        def capture(*args, **kwargs):
            bank = model._sentence_primed_bank
            snapshots.append((id(bank), bank.codes.detach().clone(),
                              derived.placement.clone(), derived.placement_witnesses.clone()))
            return path_cost(*args, **kwargs)
        monkeypatch.setattr(model, '_sentence_path_cost', capture)
        optimizer = model.getOptimizer(lr=.01)
        for _ in range(3):
            snapshots.clear()
            model.runEpoch(optimizer=optimizer, batchSize=4, split='train', max_batches=1)
            # One trial, and a second where a departure was drawn: at a look
            # or at a round of the loop where more than one operator could
            # be taken (after a look, push beside done).
            assert len(snapshots) in (1, 2)
            calls.append(len(snapshots))
            if len(snapshots) == 2:
                assert snapshots[0][0] == snapshots[1][0]
                for before, after in zip(snapshots[0][1:], snapshots[1][1:]):
                    torch.testing.assert_close(before, after, atol=0, rtol=0)
            for audit in model._sentence_credit_audits:
                reconstruction = audit['components'][..., 0]
                assert torch.isfinite(reconstruction).all() and reconstruction.ge(0).all()
                costs.append(reconstruction.tolist())
        assert derived.context_audit()
        import json
        (tmp_path/'certificate.json').write_text(json.dumps(dict(
            paired_snapshot_equality=True, path_cost_calls=calls, reconstruction_costs=costs), indent=2))
    finally:
        model.End(); model.symbolSpace.soft_reset()
