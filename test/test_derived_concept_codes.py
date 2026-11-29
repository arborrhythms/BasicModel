"""§13.4: occurrence conduction, native ownership and checkpoint contracts.

The outgoing lookup/blend tests are retained in review13-settled-before.
The settled native-subspace arithmetic is in test_review13_subspaces.py.
"""
import pytest
from Memory import STM0
from types import SimpleNamespace
import torch
from torch import nn
from test_review13_subspaces import fixture as native_fixture, word


def fixture():
    cs, cb, _, alloc = native_fixture(meaning_pairs=2, batch_size=2)
    return cs, cb, alloc


def test_predicted_rows_do_not_cross_streams_or_read_placement_conduction():
    from Memory import LTM0
    from Meaning import ConceptualMeaning
    cs, cb, alloc = fixture()
    a, b, c = [word(cs, [(p, 1.)]) for p in (4, 7, 8)]
    store = STM0(3, capacity=8, relation_capacity=8192)
    cs.symbolSpace = SimpleNamespace(ltm_store=store)
    from ClauseRow import attach_clause_index
    attach_clause_index(SimpleNamespace(), store, cs)
    root = alloc.parts.add(cs.concept_id_at_row(a), cs.concept_id_at_row(b))
    row = store.append_meaning(ConceptualMeaning(torch.eye(3), torch.tensor([True,False,False]),
         sentence_kind='idea', role_refs=(('sym', root), None, None)), evidence=(1.,0.))
    cb.mereology.placement[[a,b,c]] = torch.tensor([[1.,0.],[1.,0.],[0.,1.]])
    cb.mereology.placement_witnesses[[a,b,c]] = 1
    # Neither recalled relations nor nearby placements write the prediction.
    cs.prime_seen(torch.tensor([[a],[c]]))
    surface = cs.prime_seen(torch.tensor([[a],[c]]))
    assert surface.eq(1).all()
    cs._expected_knowing[0,b]=torch.tensor([.3,.7])
    surface=cs.relevance_weights(batch=2)
    torch.testing.assert_close(surface[0,b],torch.tensor(1.7))
    assert surface[1,b]==1 and cs.placement_context(0)[b]==0
    assert not hasattr(cs, '_last_occurrence_priming')
    assert len(store) == 1


def test_frozen_lookup_does_not_admit_symbol_concept_pairs():
    cs, cb, alloc = fixture()
    row = word(cs, [(4, 1.)])
    before = alloc.next_id, tuple(alloc.layer()._tensor_row_keys)
    cs._online_learning_frozen = True
    cb.lookup_rows(torch.tensor([row, 20]))
    assert (alloc.next_id, tuple(alloc.layer()._tensor_row_keys)) == before


@pytest.mark.usefixtures('taught_models')
def test_actual_serial_leaf_pairs_forms_and_meanings_and_perception_owns_forms(eager_reading):
    from test_mm_xor import _fresh_model
    model, _, _ = _fresh_model('data/XOR_grammar.xml')
    model.train()
    # MTM nominates a form on recurrence (sigma-pi §21, rule 20).
    from nomination_fixtures import nominated_forms
    nominated_forms(model, ['hello world', 'hello there'])
    model.forward(model.inputSpace.prepInput(['hello world', 'hello there']))
    owner = model._concept_owner()
    cb = owner.similarity_codebook
    assert not isinstance(cb.W, nn.Parameter)
    rows = model.inputSpace._ar_grammar_object_rows
    atoms = model.inputSpace._ar_grammar_object_atoms
    store = owner._closed_clause_store()
    seats = {owner._concept_row_of(seat.concept) for seat in model.languageSpace.parts_of_speech.seats.by_name.values()}
    # The declared classes of words and objects are seated with the
    # grammar's declarations (sigma-pi §21, rule 20).
    declared = {owner._concept_row_of(cid) for cid in owner._concept_allocator.declared_classes.values()}
    assert bool((rows[:, :1] >= 0).all())
    # Each word read has its blank object one order above it (rule 20): the
    # grammar's object rows are the blanks, each read through its word's
    # form, and the words' own rows are seated beside them.
    words = rows.clone()
    for index, row in enumerate(rows.reshape(-1).tolist()):
        if row >= 0:
            obj = owner.concept_id_at_row(row)
            assert 'blank' in owner._concept_allocator.symbol_types[obj]
            word, = (w for w, objs in owner._concept_allocator.named_identities.items() if obj in objs)
            words.view(-1)[index] = owner._concept_row_of(word)
    assert set(owner._concept_allocator.layer()._tensor_row_keys) == set(rows[rows>=0].tolist()) | set(words[words>=0].tolist()) | {owner._concept_row_of(cid) for cid in owner._concept_allocator.formal_arguments.values()} | seats | declared
    width = cb.mereology.percept_width
    torch.testing.assert_close(atoms[rows>=0][..., :width], cb.lookup_rows(words[rows>=0])[..., :width])
    assert cb.mereology.placement_witnesses[words[rows>=0]].gt(0).all()
    assert not atoms[rows>=0][..., cb.mereology.percept_event_width:].any()
    opt = model.getOptimizer(lr=.01)
    groups = model.objective_parameter_groups(opt)
    assert any(p is model.perceptualSpace.subspace.what.W for p in groups['reconstruction'])
    assert all(p is not model.perceptualSpace.subspace.what.W for p in groups['output'])


def test_readback_audit_distinguishes_code_priming_and_ties():
    from SentenceUnderstanding import PrimedSymbols, readback_decisions
    rows = torch.tensor([[0,1],[0,1],[0,1]])
    codes = torch.tensor([[[1.,0.],[0.,1.]], [[1.,0.],[1.,0.]], [[1.,0.],[1.,0.]]])
    bank = PrimedSymbols(rows, codes, torch.tensor([[1.,1.],[1.,2.],[1.,1.]]),
        torch.ones_like(rows, dtype=torch.bool), rows[:,:,None], torch.ones(3,2,1,dtype=torch.bool))
    decisions = readback_decisions(torch.tensor([[[1.,0.]]]*3), torch.ones(3,dtype=torch.long), bank,
                                  torch.ones(3,dtype=torch.bool))
    assert [row['decided_by'] for row in decisions] == ['code', 'priming', 'tie']
    assert [row['changed_winner'] for row in decisions] == [False, True, False]


def test_percept_lookup_checkpoint_has_no_independent_word_state():
    cs, cb, _ = fixture()
    row = word(cs, [(4, .75), (7, -.25)])
    state = cb.state_dict()
    other, other_cb, _ = fixture()
    other_row = word(other, [(4, .75), (7, -.25)])
    other_cb.load_state_dict(state)
    torch.testing.assert_close(other_cb.lookup_rows(other_row), cb.lookup_rows(row))
    assert all('W' != name for name, _ in other_cb.named_parameters())
