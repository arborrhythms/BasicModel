"""Sensory rows must remain useful even without lexical or object premises."""
import torch


def test_numeric_rows_reach_candidates_without_creating_any_concepts():
    from recon_bench import _build_model
    model, *_ = _build_model('data/MM_xor.xml')
    owner = model._concept_owner()
    before = set(owner._concept_allocator.concepts)
    sample = torch.tensor([[[.25], [.75]], [[.75], [.25]]])
    try:
        for _ in range(6):
            model.numeric_percepts.read(sample)
            assert set(owner._concept_allocator.concepts) == before
        # A row read is published at the close of the sentence.
        model._flush_partspace_promotions()
        basic = owner.basic_percepts
        assert len(basic.place_rows) == 2
        assert sum(basic.is_value(row) for row in basic.promoted_rows) == 2
        assert not owner._concept_allocator.brought
        assert owner._percept_field.values.any()
        current, _ = owner._delay_state('percept')
        assert current[list(basic.promoted_rows)].amax(-1).all()
        # A built model is off the tape (local learning): the read's own
        # derivative is taken on a tape of this test's.
        owner.order_zero.candidate_weight.requires_grad_(True)
        candidates = owner.order_zero_field(current[:len(basic.index)].unsqueeze(2),
                                             range(len(basic.index)), owner.order_zero.candidate_seats)
        assert candidates.abs().sum() > 0
        grad, = torch.autograd.grad(candidates.square().sum(), owner.order_zero.candidate_weight)
        assert grad[:, list(basic.promoted_rows)].abs().sum(0).gt(0).all()
    finally:
        model.End()


def test_scalar_views_stay_in_mtm_without_publishing_a_definition(tmp_path, monkeypatch):
    from test_compiled_word_chunk import _tiny_canonical_model
    from ImagePercepts import observe, perceive_level as perceive
    from WordTies import ties
    model = _tiny_canonical_model(tmp_path, monkeypatch, batch_size=1)
    try:
        owner = model._concept_owner()
        word = owner.interpret.declare_word(model.perceptualSpace.percept_store.spell_out(b'alpha'),
            model.wholeSpace.property_rows_for_bytes('alpha'), form='alpha')
        before = set(owner._concept_allocator.concepts)
        ref = ('bp', perceive(owner, 1.))
        for _ in range(8):
            assert observe(owner, word, 1., ref, stream=0) is None
        entry, = [e for e in owner.mtm.entries.values() if e.refinement.get('defining_word') == word]
        assert entry.count == 8 and entry.refinement['members'] == ((ref, ref),)
        assert set(owner._concept_allocator.concepts) == before
        assert not ties(owner).ties and not owner.definitions.objects(word)
    finally:
        model.End()
