"""Identity by construction, dense binding only, and trust as an evidence pair."""
from Memory import Ideas
import copy
import pytest
import torch
from nomination_fixtures import recurrent_word


def identity_bank(capacity=512):
    from Layers import RadixLayer
    from WordIdentity import WordIdentity
    store = RadixLayer(64, initial_cap=capacity)
    store.identity = WordIdentity(store)
    return store.identity


def test_forms_anagrams_length_and_nontrivial_containment():
    bank = identity_bank()
    words = [b'circus', b'cursic', b'cirrus', b'bana', b'banana', b'cat',
             b'concat', b'aba', b'ababa', b'an', b'and', b'ant']
    for word in words:
        ids = bank.admit(word)
        rows = bank.store._basis.lookup_rows(torch.tensor(ids))
        torch.testing.assert_close(rows.amax(0), bank.form(word), rtol=0, atol=0)
        assert bank.spelling(bank.parts(word)) == word
    assert len({bank.word_rows[w] for w in words}) == len(words)
    for a, b in [(b'bana', b'banana'), (b'cat', b'concat'), (b'aba', b'ababa')]:
        assert set(bank.words[a]) < set(bank.words[b])
        assert (bank.form(a) <= bank.form(b)).all()
    # With no end marks, a form inside a form is inside its code.
    for b in [b'and', b'ant']:
        assert set(bank.words[b'an']) < set(bank.words[b])
        assert (bank.form(b'an') <= bank.form(b)).all()
    # The anagrams are told apart by an added part.
    assert set(bank.words[b'circus']) != set(bank.words[b'cursic'])
    for n in range(1, 33):
        bank.admit(b'a'*n)
        # No block of lengths: the code is the parts half alone (rule 50).
        assert bank.form(b'a'*n).shape[-1] == bank.pair_dim == 64
    assert len({bank.word_rows[b'a'*n] for n in range(1, 33)}) == 32
    assert bank.audit()['containment_violations'] == 0


def test_mint_rekeys_existing_word_and_checkpoints_without_global_rng():
    bank = identity_bank()
    state = torch.get_rng_state().clone()
    bank.admit(b'calaba')
    old_row = bank.word_rows[b'calaba']
    bank.admit(b'cabala')
    assert torch.equal(state, torch.get_rng_state())
    # The two have the same characters and the same runs of two; each, a
    # stored form, is a part of its own (rule 43), which the other does not
    # hold, so neither lies inside the other and no run is added.
    assert bank.added == {'calaba': None, 'cabala': None}
    assert ('part', 'cabala') in bank.words[b'cabala'] and ('part', 'cabala') not in bank.words[b'calaba']
    assert ('part', 'calaba') in bank.words[b'calaba'] and ('part', 'calaba') not in bank.words[b'cabala']
    assert not bool((bank.form(b'calaba') <= bank.form(b'cabala')).all())
    assert not bool((bank.form(b'cabala') <= bank.form(b'calaba')).all())
    assert bank.word_rows[b'calaba'] == old_row
    assert not torch.equal(bank.form(b'calaba'), bank.form(b'cabala'))
    for word in [b'calaba', b'cabala']:
        assert bank.spelling(bank.parts(word)) == word
    restored = identity_bank()
    restored.store.load_state_dict(bank.store.state_dict())
    restored.store.load_vocab_extras(bank.store.vocab_extras())
    assert restored.audit() == bank.audit()
    assert not hasattr(restored, 'projection') and not hasattr(bank, 'binding')


def test_fixed_atoms_survive_optimizer_and_composition_uses_the_native_cube():
    bank = identity_bank()
    ids = bank.admit(b'hello')
    before = bank.form(b'hello')
    weights = bank.store._basis.W
    optimizer = torch.optim.AdamW([weights], lr=.1, weight_decay=.1)
    bank.store._basis.lookup_rows(torch.tensor(ids)).sum().backward()
    optimizer.step()
    torch.testing.assert_close(bank.store._basis.lookup_rows(torch.tensor(ids)).amax(0), before, rtol=0, atol=0)
    other = identity_bank()
    assert not hasattr(bank, 'projection') and not hasattr(other, 'projection')
    # The bank learns no projection. Its only parameters are those of its
    # basic percepts' two Pi layers, SparsePositivePi since e10ce762c3. They
    # hold observed conjunctions and no dense candidates.
    assert bank.basic.pi.n_candidates == bank.basic.value_pi.n_candidates == 0
    assert {name for name, _ in bank.named_parameters()} == {f'basic.{pi}.raw_values' for pi in ('pi', 'value_pi')}
    assert bool(((before >= 0) & (before <= 1)).all())
    assert before[:64].norm() > 0 and before[64:].count_nonzero() == 0
    assert bank.spelling(ids) == b'hello'


def test_spelling_reads_the_stored_table():
    from WordIdentity import base_atoms
    bank = identity_bank()
    bank.admit(b'calaba'); bank.admit(b'cabala')
    assert bank.spelling(bank.admit(b'cabala')) == b'cabala'
    assert bank.spelling(bank.admit(b'calaba')) == b'calaba'
    # A code that is no stored form has no spelling.
    unseen = identity_bank()
    rows = [unseen._atom(atom) for atom in base_atoms(b'circus')]
    assert not unseen.words and unseen.spelling(rows) is None


@pytest.mark.parametrize('complete_first', [False, True])
def test_live_mint_rekeys_pending_and_completed_definitions(tmp_path, complete_first):
    from test_grounded_xor import grounded_model
    model, _ = grounded_model(tmp_path, 8)
    cs = model._concept_owner()
    bank = model.perceptualSpace.percept_store.identity
    try:
        first = recurrent_word(cs.interpret, [], [], form='calaba')
        from reading_fixtures import supply_object
        if complete_first:
            supply_object(cs, first)
        second = recurrent_word(cs.interpret, [], [], form='cabala')
        if not complete_first:
            supply_object(cs, first)
        supply_object(cs, second)
        assert first != second
        for raw, word in [(b'calaba',first),(b'cabala',second)]:
            assert cs.definitions.word(identity=bank.word_rows[raw]) == word
            assert set(cs.definitions.description(word)['parts'][0]) == set(bank.admit(raw))
            assert bank.spelling(bank.parts(raw)) == raw
    finally:
        model.End(); model.symbolSpace.soft_reset()


def test_numeric_mm_keeps_its_original_geometry():
    """MM_text has the part map: its percept is 64 parts and 64 wholes, with
    the where and the when."""
    from test_mm_xor import _fresh_model
    from WordIdentity import WordIdentity
    from architecture import WHERE_WIRES, WHEN_WIRES
    model, _, _ = _fresh_model('data/MM_text.xml')
    try:
        assert model.perceptualSpace.subspace.muxedSize == 64 + 64 + WHERE_WIRES + WHEN_WIRES
        assert isinstance(getattr(model.perceptualSpace.percept_store, 'identity', None), WordIdentity)
    finally:
        model.End(); model.symbolSpace.soft_reset()


@pytest.mark.parametrize('trust,polarity,expected', [(.7,True,(.7,0.)),(-.4,True,(0.,.4)),
    (.7,False,(.7,0.)),(-.4,False,(0.,.4)),(0.,True,(0.,0.))])
def test_trust_to_pair_and_negation(trust, polarity, expected):
    from Memory import LTM0
    from Meaning import ConceptualMeaning
    store = Ideas(4, capacity=4, relation_capacity=8192, address_domain='stm-v1', working=True)
    meaning = ConceptualMeaning(torch.ones(3,4), torch.tensor([True,False,False]),
                                 polarity=polarity)
    row = store.append_meaning(meaning, trust=trust)
    torch.testing.assert_close(torch.tensor(store.evidence_of(row)), torch.tensor(expected))
    assert 'trust' in store.state_dict()
    assert float(store.trust[row]) == pytest.approx(expected[0]-expected[1])


@pytest.mark.usefixtures('taught_models')
def test_live_grammar_uses_sparse_index_dense_nonzero_roots_and_exact_rung0(monkeypatch, eager_reading):
    from test_mm_xor import _fresh_model
    from Language import ConjunctionLayer, DisjunctionLayer
    model, _, data = _fresh_model('data/XOR_grammar.xml')
    try:
        # The forms are words, nominated by MTM before the epoch.
        from nomination_fixtures import nominated_forms
        nominated_forms(model, ['hello world', 'loving there'])
        optimizer = model.getOptimizer(lr=.01)
        # The end of a training brick releases the graph and its report.
        # Inspect the primed forms and finite credit at that boundary.
        release = model._release_trained_brick
        checked = []
        def before_release():
            record = model._last_sentence_understanding
            assert record is not None and record.primed.forms is not None
            assert model._last_sentence_credit['components'][:, 0].isfinite().all()
            checked.append(True)
            release()
        monkeypatch.setattr(model, '_release_trained_brick', before_release)
        model.runEpoch(optimizer=optimizer, batchSize=4, split='train')
        assert checked
        identity = model.perceptualSpace.percept_store.identity
        owner = model._concept_owner()
        words = [b'hello', b'world', b'loving', b'there']
        dense = []
        for word in words:
            native = owner.interpret.word_for_form(word)
            assert native is not None
            # The word has no object (rule 20) and stands for itself.
            assert owner.interpret.forward(native) is None
            row = owner._concept_row_of(native)
            sparse = owner.similarity_codebook.lookup_rows(row)
            basic = owner.basic_percepts
            literal = basic.code(basic.words[native])
            torch.testing.assert_close(literal[:identity.width], identity.form(word), rtol=0, atol=0)
            # After training, the concept reads a weighted collection of
            # literals. Check its form against the independent scalar read.
            members = sorted((p, w) for r, p, w in owner.order_zero_reads() if r == row and w > 0)
            # Without positive reads the word retains its own percept.
            if not members:
                members = [(basic.words[native], 1.)]
            weights = sparse.new_tensor([w for _, w in members])
            codes = (basic.what_weights([p for p, _ in members]) if basic.full else
                     torch.stack([basic.code(p) for p, _ in members]))
            expected = ((codes * weights[:, None]).sum(0) / weights.sum()).clamp(0, 1)
            torch.testing.assert_close(sparse[:basic.width], expected, rtol=0, atol=0)
            dense.append(sparse)
        for layer in [ConjunctionLayer(), DisjunctionLayer()]:
            roots = torch.stack([layer.compose(dense[a],dense[b]) for a,b in [(0,1),(0,3),(2,1),(2,3)]])
            assert (roots.norm(dim=-1)>0).all()
        assert identity.audit()['reconstruction_errors'] == 0
    finally:
        model.End(); model.symbolSpace.soft_reset()
