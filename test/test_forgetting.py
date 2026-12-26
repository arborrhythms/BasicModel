"""LTM turnover in Sleep, stable references and gradual detail loss."""
import copy
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from Forgetting import ForgettingConfig, forget, sleep_pass
from Memory import LTM0, Ideas
from Meaning import ConceptualMeaning
from nomination_fixtures import recurrent_word
from architecture import WHERE_WIRES, WHEN_WIRES

#: The percept band (.where and .when) of these stores, and their width: the band and four wires of content.
BAND = WHERE_WIRES + WHEN_WIRES
WIDTH = BAND + 4


def config(**kwargs):
    return replace(ForgettingConfig(high_water=.8, low_water=.5), **kwargs)


def append(store, index, *, trust=.5, surprise=-1., evidence=None):
    point = torch.zeros(store.nDim); point[-4] = 1.
    return store.append_idea(point, trust=trust, surprise=surprise, evidence=evidence)


def full_store():
    store = LTM0(WIDTH, capacity=10, percept_width=BAND)
    for i in range(8):
        append(store, i)
    return store




def test_a_pass_selects_the_oldest_without_moving_addresses():
    store = full_store()
    ids = torch.tensor([store.row_name(row) for row in range(len(store))])
    assert forget(store, config(), open_sentence=True) is None
    report = forget(store, config())
    assert report['before'] == 8 and report['after'] == 5
    torch.testing.assert_close(torch.tensor([store.row_name(row) for row in range(len(store))]), ids[3:])
    # Below high water a pass decays and drops nothing.
    assert forget(store, config())['after'] == 5
    for i in range(8, 11):
        append(store, i)
    assert forget(store, config())['after'] == 5






def test_ideas_forget_lower_surprise_at_equal_trust_and_age():
    store = Ideas(4, capacity=2, relation_capacity=8192, address_domain='stm-v1', working=True)
    meaning = ConceptualMeaning.from_description(torch.tensor([1., 0., 0., 0.]))
    for surprise in (.9, .05):
        store.append_meaning(meaning, trust=.5, surprise=surprise)
    assert store.slots.shape == (2, 4)
    torch.testing.assert_close(store.trust, torch.full((2,), .5))
    torch.testing.assert_close(store.activity, torch.tensor([.9, .05]))
    high, low = [store.row_name(i) for i in range(2)]
    report = forget(store, config())
    assert report['before'] == 2 and report['after'] == 1
    assert store.index_of_row(low) is None and store.index_of_row(high) == 0




def test_protected_and_live_roots_survive_and_block_unsafe_target():
    store = full_store()
    store.activity[:3] = 1.
    roots = tuple(store.occurrence_of(i) for i in (3, 4, 5))
    before = copy.deepcopy(store.state_dict())
    with pytest.warns(RuntimeWarning, match='low water'):
        report = forget(store, config(), retained_occurrences=roots)
    assert not report['target_reached'] and len(store) == 6
    for key in ('slots', 'trust', 'referent'):
        torch.testing.assert_close(before[key][:6], store.state_dict()[key][:6])
    assert all(store.location(reference) is not None for reference in roots)


def linked_store():
    store = Ideas(4, capacity=4, percept_width=0, relation_capacity=8192, address_domain='stm-v1', working=True)
    child = append(store, 0, trust=0.)
    ref = store.occurrence_of(child)
    parent = store.append_meaning(replace(ConceptualMeaning.from_description(torch.ones(4)),
        role_refs=(ref, None, None)), trust=.9)
    append(store, 2, trust=.7)
    append(store, 3, trust=.8)
    return store, ref, store.occurrence_of(parent)


def test_idea_deletion_releases_its_identity_next_pass():
    store, child, parent = linked_store()
    cfg = config()
    # The identity is protected by the dependency snapshot. Its parent has
    # its own value; deleting that parent releases the identity next pass.
    store.activity[1] = 0.
    with pytest.warns(RuntimeWarning, match='low water'):
        report = forget(store, cfg,
                        retained_occurrences=tuple(store.occurrence_of(i) for i in (2, 3)))
    assert store.index_of_row(child[2]) is not None
    assert store.index_of_row(parent[2]) is None
    assert bool(store.forget_pending)
    report = forget(store, cfg)
    assert store.index_of_row(child[2]) is None
    assert report['target_reached']


def test_live_parent_pins_its_child():
    store, child, parent = linked_store()
    forget(store, config(), retained_occurrences=(parent,))
    assert store.index_of_row(child[2]) is not None
    assert store.meaning_of(store.index_of_row(parent[2])).role_refs[0] == child


def test_wording_is_one_stage_and_checkpoint_preserves_the_result():
    store = full_store()
    old = store.row_name(0)
    assert forget(store, config())['after'] == 5
    restored = LTM0(WIDTH, capacity=10, percept_width=BAND)
    restored.load_state_dict(store.state_dict())
    assert int(restored.forget_passes) == 1
    append(restored, 20)
    assert restored.index_of_row(old) is None




def test_transitive_row_has_its_own_utility():
    from Memory import LTM1
    from Forgetting import forget_parts
    store = LTM1(capacity=5)
    rows = [store.add(left, right, truth_plus=1, surprise=utility)
            for left, right, utility in ((10, 20, .1), (20, 30, .2), (10, 30, .9))]
    low = store.add(40, 50, truth_plus=.5, surprise=0.)
    cfg = config()
    forget_parts(store, cfg)
    assert store.contains(rows[2]) and store.contains(rows[1])
    assert not store.contains(rows[0]) and not store.contains(low)


def test_disabled_setting_and_a_pass_below_high_water():
    store = full_store()
    assert forget(store, config(enabled=False)) is None
    before = store.activity[:8].clone()
    assert forget(store, config(high_water=1.))['after'] == 8
    assert bool((store.activity[:8] < before).all())


def test_partial_checkpoint_cannot_infer_missing_trust_or_forgetting_state():
    store = full_store()
    state = copy.deepcopy(store.state_dict())
    del state['trust']
    del state['forget_passes']
    restored = LTM0(WIDTH, capacity=10, percept_width=BAND)
    with pytest.raises(ValueError, match='checkpoint column'):
        restored.load_state_dict(state)
    assert len(restored) == 0


def test_sleep_keeps_mtm_indices_across_close_and_compaction_until_release():
    from Memory import MediumTermMemory
    store = full_store()
    pool = MediumTermMemory(horizon=1)
    owner = SimpleNamespace(mtm=pool)
    store.__dict__['_concept_owner'] = lambda: owner
    model = SimpleNamespace(symbolSpace=SimpleNamespace(ltm_store=store))
    unused, identity, event = (store.occurrence_of(i) for i in range(3))
    pool.open(identity, kind=1, when=0, value=store.point_of_row(identity))
    pool.alternative(identity, when=1)
    pool.event(identity, event, verb=2, role=2, when=1, timeline=1)
    pool.close(store, stream=0, references=(identity,))
    assert sleep_pass(model, config=config())['after'] == 5
    assert store.location(unused) is None
    assert store.location(identity) == 0 and store.location(event) == 1
    assert pool.token_of(identity) == identity
    pool.close(store, stream=0)
    pool.close(store, stream=0)
    assert pool.token_of(identity) is None
    for i in range(3):
        append(store, i)
    assert sleep_pass(model, config=config())['after'] == 5
    assert store.location(identity) is None and store.location(event) is None


def test_sleep_pass_rebuilds_truth_and_preserves_predictor_tensors(monkeypatch):
    store = full_store()
    tensor = torch.randn(2, 3, 4)
    before = tensor.clone()
    roots = [store.occurrence_of(7)]
    calls = []
    model = SimpleNamespace(symbolSpace=SimpleNamespace(ltm_store=store,
        what_memory=None, expectation=SimpleNamespace(_inter_context_occurrences=[roots], context=tensor),
        truth_layer=SimpleNamespace(sync_from_ltm=lambda: calls.append(True))), _open_sentence_slot=None)
    monkeypatch.setattr(ForgettingConfig, 'from_xml', classmethod(lambda cls: config()))
    assert sleep_pass(model)['after'] == 5
    assert calls == [True] and store.index_of_row(roots[0][2]) is not None
    torch.testing.assert_close(tensor, before)


def test_taxonomy_and_definitions_share_part_retention_not_ltm1_row_ownership():
    from test_word_interpretation import _operator
    from ClauseRow import Clause, attach_clause_index
    from order_fixtures import force_order
    cs, interpret = _operator()

    def named(parts, form):
        """A word given an object of order zero, read through to that object."""
        word = recurrent_word(interpret, parts, [1], form=form)
        obj = cs.new_concept()
        force_order(cs, obj, 0)
        cs._csw_concept_row(0, obj)
        assert interpret.define(word, obj)
        return interpret.forward(word)

    left, right = named([7], 'cat'), named([8], 'animal')
    store = LTM0(cs.nDim, capacity=4)
    attach_clause_index(SimpleNamespace(), store, cs)
    with torch.no_grad():
        cs.similarity_codebook.W[cs._concept_row_of(left)].fill_(.25)
        cs.similarity_codebook.W[cs._concept_row_of(right)].fill_(.5)
    store._predicate_kind = lambda ref: 'part'
    clause = Clause(ConceptualMeaning(torch.ones(3, cs.nDim), torch.ones(3, dtype=torch.bool)),
                    relation='part', refs=(left, left, right))
    row = store.write_clause(clause, trust=0.)
    assert store.write_clause(clause, trust=0.) == row  # dedup keeps its support
    assert store.parts is cs._concept_allocator.parts
    edge = store.parts.find(left, right)
    assert row == ('sym', edge)
    for i in range(1, 4):
        store.append_idea(torch.ones(cs.nDim), trust=1.)
    forget(store, config())
    assert store.parts.contains(edge)
    store.parts.retain([i for i in store.parts.indices().tolist() if i != edge])
    assert store.parts.find(left, right) is None


def test_nothing_but_sleep_forgets(monkeypatch):
    """A boundary of a document, an epoch or a served request leaves a full
    store as it is; Sleep brings it down (Alec, 2026-12-11)."""
    from Models import BasicModel
    from Sleep import sleep
    store = full_store()
    model = SimpleNamespace(symbolSpace=SimpleNamespace(ltm_store=store, what_memory=None,
        expectation=None, truth_layer=None), _open_sentence_slot=None, stateless=False,
        conceptualSpaces=[], training=False, _detach_persistent_state=lambda: None)
    monkeypatch.setattr(ForgettingConfig, 'from_xml', classmethod(lambda cls: config()))
    BasicModel.post_tick_compact(model)
    assert len(store) == 8 and int(store.forget_passes) == 0
    report = sleep(model)
    assert report['forgetting']['after'] == len(store) == 5 and int(store.forget_passes) == 1


def test_real_model_forgets_in_sleep_then_reads_writes_and_reloads(
        tmp_path, monkeypatch, eager_reading, capsys):
    _model_turnover(tmp_path, monkeypatch, capsys, declared=True)


@pytest.mark.usefixtures('taught_models')
def test_unforced_grammar_turnover_reports_its_retained_occurrences(
        tmp_path, monkeypatch, eager_reading, capsys):
    _model_turnover(tmp_path, monkeypatch, capsys, declared=False)


def _model_turnover(tmp_path, monkeypatch, capsys, *, declared):
    from Models import BaseModel, BasicModel
    from What import What
    from test_compiled_word_chunk import _tiny_canonical_model
    restore = BaseModel.load_weights
    # Alec's §44.2 port supplies completed clauses to the memory mechanism.
    # The separate unforced case still reports the full grammar's writes.
    # Keep the original capacity and thresholds: start at eight, retain six.
    settings = dict(forgetHighWater=8/32, forgetLowWater=6/32, forgetting=True)
    # Isolate document turnover from conceived absences. Their separate
    # certificates exercise the native omission writer and capacity guards.
    turnover_training = dict(expectationOmissionThreshold=1.)
    model = _tiny_canonical_model(tmp_path, monkeypatch, batch_size=1,
        word_buckets='16', ltm_capacity=32, episodic_concepts=4,
        architecture_overrides=settings, training_overrides=turnover_training)
    assert type(model) is BasicModel
    model._tensor_peer_while_eager = True
    model.stateless = False
    # These are known words. The declared-clause arm tests memory turnover;
    # it makes no claim that the untrained parser learned those clauses.
    from test_definition_rows import admit
    words = {word: admit(model, word) for word in ('cat', 'dog', 'bird', 'horse')}
    data = model.inputSpace.data
    monkeypatch.setattr(data, 'has_supervised_outputs', False)
    store = model.symbolSpace.ltm_store
    assert store.capacity == 32
    counters = ('forget_passes', 'forget_pending')
    retained_reads = []
    # The field of understanding each unforced reading leaves, read when its
    # sentence closes: the document's end releases it with the rest of the
    # sentence scratch (``dispatch_per_row_reset``, e36c882efe, whose
    # contract is test_data_ownership_contract.py).
    left_fields = []
    def document(name, sentences):
        data.source_addresses = {'validation': [dict(document=name, document_key=name,
            sentence=i, split='validation') for i in range(len(sentences))]}
        model._thought_document_ends = (True,)
        with torch.no_grad():
            if declared:
                from ClauseRow import Clause, Composition
                from Extension import ConceptSet, Node
                owner = model._concept_owner()
                for text in sentences:
                    word, obj = words[text]
                    point = owner.similarity_codebook.lookup_rows(owner._concept_row_of(obj)).detach().clone()
                    extension = (Node(ConceptSet(torch.tensor([obj], device=point.device),
                        point.new_tensor([[1., 0.]])), reference=('sym', obj)),)
                    meaning = replace(ConceptualMeaning.from_description(point),
                        role_refs=(('sym', obj), None, None), extension=extension)
                    clause = Clause(meaning, point=point, evidence=(1., 0.),
                        composition=Composition(point, reference=obj, word_id=word, extension=meaning.extension))
                    row = store.write_clause(clause, trust=1., stream=0)
                    retained_reads.append(store.meaning_of(row))
                    model._advance_when_time()
                model._end_step()
            else:
                for idx, sent in enumerate(sentences):
                    # runBatch closes one presentation. Mark the same final
                    # document boundary as the normal epoch driver.
                    model._thought_document_ends = (idx + 1 == len(sentences),)
                    inputs = model.inputSpace.prepInput([sent])
                    model.runBatch(train=False, batchSize=1, split='validation',
                        batch_override=(inputs, torch.empty(1, 0)), source_rows=[[idx]],
                        questions=(What.present(0, split='validation'),))
                    left_fields.append(model._last_sentence_field)
                    if idx + 1 < len(sentences):
                        model.flush_word_buffers()
                        model.dispatch_sentence_soft_reset([False])
                        model.dispatch_per_row_reset([False])
                        model.dispatch_soft_reset()
                        model.post_tick_compact()
        model._thought_document_ends = ()
        model.flush_word_buffers()
        model.dispatch_sentence_soft_reset([True])
        model.dispatch_per_row_reset([True])
        model.dispatch_soft_reset()
        model.post_tick_compact()
    try:
        # The live document can protect every occurrence it creates.
        # Two older, independent heads give Sleep genuine eviction choices.
        if not declared:
            append(store, 0)
            append(store, 1)
            old_heads = {store.row_name(i) for i in range(2)}
        document('first', ['cat', 'dog', 'bird', 'horse'] * 2)
        # The document's end forgets nothing; Sleep does.
        assert int(store.forget_passes) == 0 and len(store) >= 8
        model.sleep()
        report = store.last_forgetting_report
        assert int(store.forget_passes) == 1
        assert report['before'] >= 8 and report['after'] == len(store)
        assert 6 <= len(store) < report['before']
        if not declared:
            assert old_heads.isdisjoint(store.row_name(i) for i in range(len(store)))
        assert report['target_reached'] == (len(store) == 6)
        assert bool(store.forget_pending) == (len(store) > 6)
        messages = capsys.readouterr().out
        assert f'[LTM forgetting] {report}' in messages
        print(f'[LTM forgetting] {report}')
        checkpoint = tmp_path/'after-forgetting.ckpt'
        # A save sleeps first: one more pass, and what is saved is its result.
        model.save_weights(str(checkpoint))
        assert int(store.forget_passes) == 2
        snapshot = {name: getattr(store, name).clone() for name in counters}
        occupancy = len(store)
        addresses = torch.tensor([store.row_name(row) for row in range(occupancy)])
        document('second', ['dog', 'cat'])
        assert int(store.forget_passes) == 2
        model.sleep()
        assert int(store.forget_passes) == 3
        second_report = store.last_forgetting_report
        assert second_report['before'] > occupancy
        assert len(store) == second_report['after']
        assert any(store.row_name(row) not in addresses.tolist() for row in range(len(store)))
        if declared:
            assert retained_reads[-1] is not None
            # The field survives in the entry, not as a second stored tree.
            assert store.episodic_concepts[len(store)-1].eq(words['cat'][1]).any()
        else:
            assert left_fields and all(field is not None for field in left_fields)
    finally:
        model.End()
    fresh = tmp_path/'fresh'
    fresh.mkdir()
    restored = _tiny_canonical_model(fresh, monkeypatch, batch_size=1,
        word_buckets='16', ltm_capacity=32, episodic_concepts=4,
        architecture_overrides=settings, training_overrides=turnover_training)
    try:
        assert restore(restored, str(checkpoint), require_match=True)
        loaded = restored.symbolSpace.ltm_store
        assert len(loaded) == occupancy
        torch.testing.assert_close(torch.tensor([loaded.row_name(row) for row in range(occupancy)]), addresses, rtol=0, atol=0)
        for name, value in snapshot.items():
            torch.testing.assert_close(getattr(loaded, name), value, rtol=0, atol=0)
        assert all(loaded.meaning_of(i) is not None for i in range(occupancy))
    finally:
        restored.End()






@pytest.mark.parametrize('kwargs', [{'low_water': .9}])
def test_invalid_configuration_fails_before_a_pass(kwargs):
    with pytest.raises(ValueError):
        config(**kwargs)


def test_checkpoint_cannot_resize_the_constructed_inventory():
    store = full_store()
    restored = LTM0(WIDTH, capacity=20, percept_width=BAND)
    with pytest.raises(ValueError, match='capacity/width'):
        restored.load_state_dict(store.state_dict())
    assert len(restored) == 0 and restored.capacity == 20


def test_conflicting_proof_does_not_change_another_rows_utility():
    from Forgetting import forget_parts
    from Memory import LTM1
    store = LTM1(capacity=5)
    proof = store.add(10, 20, truth_plus=1)
    store.add(20, 30, truth_plus=1)
    conclusion = store.add(10, 30, truth_plus=1)
    low = store.add(40, 50, surprise=0.)
    store.add(10, 20, truth_minus=1)
    cfg = config(low_water=.6)
    forget_parts(store, cfg)
    assert store.contains(proof) and store.contains(conclusion)
    assert not store.contains(low)


def test_compaction_preserves_protected_row_columns_and_optional_metadata():
    store = full_store()
    store.activity[7] = 1.
    key = store.row_name(7)
    before = {name: getattr(store, name)[7].clone() for name in store.columns}
    forget(store, config())
    row = store.index_of_row(key)
    assert len(store) < 8 and row is not None
    for name, value in before.items():
        torch.testing.assert_close(getattr(store, name)[row], value, msg=name)
    restored = LTM0(WIDTH, capacity=10, percept_width=BAND)
    restored.load_state_dict(store.state_dict())
    assert all(restored.meaning_of(i) is not None for i in range(len(restored)))


def test_save_sleeps_first_and_the_reloaded_model_holds_the_result(tmp_path, monkeypatch):
    """Sleep runs before a save. Of three remembered sentences in a store at
    its high water, the oldest is held by MTM and stays; the next goes whole.
    The reloaded model holds that result, and MTM's reference resolves to
    the same head with the same operands after compaction."""
    from Models import BaseModel
    from test_compiled_word_chunk import _tiny_canonical_model
    from test_item11_state_and_wff import _stm_tree, _clause_of
    restore = BaseModel.load_weights      # the fixture replaces it
    settings = dict(forgetHighWater=8/32, forgetLowWater=6/32, forgetting=True)
    make = lambda path: _tiny_canonical_model(path, monkeypatch, batch_size=1, word_buckets='16',
        ltm_capacity=32, episodic_concepts=4, architecture_overrides=settings)
    model = make(tmp_path)
    restored = None
    try:
        store, owner = model.symbolSpace.ltm_store, model._concept_owner()
        assert len(store) == 0
        heads = []
        for _ in range(3):
            a, b, ab = (torch.rand(store.nDim) for _ in range(3))
            out = store.write_wff([_clause_of(_stm_tree([a, b, ab], [(-1, -1), (-1, -1), (0, 1)], vine=[2]))])
            heads.append(out['roots'][0])
        names = lambda row: (store.row_name(row), tuple(store.row_name(r) for r in store.operands_of(row)))
        held, evicted, newest = (names(row) for row in heads)
        reference = store.occurrence_of(heads[0])
        owner.mtm.open(reference, kind=None, value=store.slots[heads[0]].detach().clone(), when=0)
        assert len(store) == 9 and int(store.forget_passes) == 0
        checkpoint = tmp_path / 'slept.ckpt'
        model.save_weights(str(checkpoint))
        assert int(store.forget_passes) == 1 and len(store) == 6
        for name in (evicted[0], *evicted[1]):
            assert store.index_of_row(name) is None
        model.End()
        model = None
        fresh = tmp_path / 'fresh'
        fresh.mkdir()
        restored = make(fresh)
        assert restore(restored, str(checkpoint), require_match=True)
        loaded, pool = restored.symbolSpace.ltm_store, restored._concept_owner().mtm
        assert len(loaded) == 6 and int(loaded.forget_passes) == 1
        for head, operands in (held, newest):
            row = loaded.index_of_row(head)
            assert row is not None
            assert tuple(loaded.row_name(r) for r in loaded.operands_of(row)) == operands
        assert pool.token_of(reference) is not None
        assert loaded.row_name(loaded.location(reference)) == held[0]
    finally:
        for current in (model, restored):
            if current is not None:
                current.End()
