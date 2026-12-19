"""Occurrence, intersentence publication and offline replay are separate."""
from types import SimpleNamespace
import pytest
import torch


def test_count_wholes_and_publish_only_between_sentences():
    from Layers import RadixLayer
    radix = RadixLayer(4, initial_cap=16, promotion_threshold=2)
    a, b, c = radix.spell_out(b'abc')
    radix.begin_turn()
    for raw in (b'ab', b'abc', b'ab', b'abc'):
        assert radix.observe_chunk(raw) is None
    assert radix.spell_out(b'abc') == [a, b, c]
    assert radix._chunk_hits == {b'ab': 2, b'abc': 2}
    assert not radix._pending_promotions
    assert radix.flush_pending_promotions()['inserted'] == 1
    ab = radix.get_id(b'ab')
    assert radix.part_groups[ab] == (a, b)
    assert radix.get_id(b'abc') is None
    radix.begin_turn()
    radix.observe_chunk(b'abc')
    assert radix.flush_pending_promotions()['inserted'] == 1
    assert radix.part_groups[radix.get_id(b'abc')] == (ab, c)


def test_sensory_observations_wait_for_the_model_boundary(monkeypatch):
    from Models import BasicModel
    from Places import register_percepts
    from test_cs_sparse_weights import _cs
    owner = _cs(nS=64, order=2)
    basic = owner.basic_percepts
    for layer in (basic.pi, basic.value_pi):
        assert layer.n_candidates == 0 and layer.candidate_weight is None
        assert not any('candidate' in name for name, _ in layer.named_parameters())
    row = basic.reserve((1,), ())
    calls = []
    publish = basic.promote
    def record(row, **kw):
        calls.append(row)
        return publish(row, **kw)
    monkeypatch.setattr(basic, 'promote', record)
    register_percepts(basic, torch.tensor([row, row]))
    assert not calls and row not in basic.promoted_rows
    model = SimpleNamespace(conceptualSpaces=(owner,), _open_sentence_slot=0)
    BasicModel._flush_partspace_promotions(model)
    assert not calls
    model._open_sentence_slot = None
    BasicModel._flush_partspace_promotions(model)
    BasicModel._flush_partspace_promotions(model)
    assert calls == [row] and row in basic.promoted_rows


def test_activity_never_mints_a_concept(monkeypatch):
    import MemoryConsolidation
    from MemoryActivity import accessed
    from test_reference_close import fixture
    resolver, store, points = fixture(percept=True)
    owner = resolver.components.owner
    before = owner._concept_allocator.next_id
    monkeypatch.setattr(MemoryConsolidation, 'consolidate', lambda *a, **kw: pytest.fail('live consolidation'))
    row = store.append_idea(points[0], surprise=.95)
    accessed(store, [row])
    assert store.referent_of(row) is None
    assert owner._concept_allocator.next_id == before


@pytest.mark.parametrize('relation', [False, True])
def test_sleep_presents_without_reinforcing_or_minting(relation, monkeypatch):
    from test_reference_close import fixture, known_concept
    from Sleep import sleep
    resolver, store, points = fixture(percept=True)
    owner = resolver.components.owner
    model = SimpleNamespace(conceptualSpace=owner, symbolSpace=SimpleNamespace(ltm_store=store))
    if relation:
        a = known_concept(owner, points[0], order=0)
        b = known_concept(owner, points[1], order=1)
        store.append_relation(a, b, truth_plus=.75, truth_minus=.25)
    else:
        store.append_idea(points[0], trust=0., surprise=.95)
    reader = owner.concept_expectation
    before = [p.detach().clone() for p in reader.parameters()]
    score = reader.score_concepts
    examples = []
    # The local learner's replay credits the score with its target.
    def capture(keys, activation, *, context, credit):
        examples.append((keys.detach().clone(), credit[0].detach().clone(), context.detach().clone()))
        return score(keys, activation, context=context, credit=credit)
    monkeypatch.setattr(reader, 'score_concepts', capture)
    held = [store.activity, store.trust, store.referent, store.parts.activity]
    saved = [t.clone() for t in held]
    monkeypatch.setattr(owner, 'new_concept', lambda **kw: pytest.fail('replay minted a concept'))
    # Ordinary Sleep still decays activity. Verify the replay boundary
    # immediately before that independent maintenance pass.
    import Forgetting
    forget = Forgetting.sleep_pass
    def checked(model):
        for value, snapshot in zip(held, saved):
            assert torch.equal(value, snapshot)
        return forget(model)
    monkeypatch.setattr(Forgetting, 'sleep_pass', checked)
    report = sleep(model, batch_size=1)
    assert report['presented'] == dict(s0=int(not relation), s1=int(relation))
    (keys, target, context), = examples
    torch.testing.assert_close(context[0], torch.cat((points[0], points[0])), atol=0, rtol=0)
    torch.testing.assert_close(keys[0, 0], points[int(relation)], atol=0, rtol=0)
    assert target[0, 0].tolist() == ([.75, .25] if relation else [1., 0.])
    assert any(not torch.equal(p, old) for p, old in zip(reader.parameters(), before))
    assert torch.equal(store.trust, saved[1]) and torch.equal(store.referent, saved[2])


@pytest.mark.usefixtures('eager_reading')
def test_ladder_counts_two_whole_occurrences_but_cannot_read_its_own_publication(tmp_path_factory):
    from test_word_store import _build
    model = _build(tmp_path_factory)
    ps = model.perceptualSpace
    store = ps.percept_store
    raw = b'feather'
    try:
        for count in (1, 2):
            with torch.no_grad():
                model._lex_embed_stem(model.inputSpace.prepInput([raw.decode()]))
            assert raw not in store.identity.word_rows
            assert store.form_hits[raw] == count
            model._flush_partspace_promotions()
            assert (raw in store.identity.word_rows) == (count == 2)
            if count == 1:
                assert store.form_hits == {raw: 1}
                data = ps.form_links.left.new_tensor([list(raw)])
                assert ps.form_links.read(data, data.new_tensor([len(raw)]), admit=False).item() == -1
            else:
                assert not store.form_hits
        assert raw in model._concept_owner().basic_percepts.form_rows
    finally:
        model.End()
