"""Detached concept readings, row lifecycle, and content-cued review."""
import copy
import weakref
from types import SimpleNamespace

import pytest
import torch

from EpisodicMemory import select
from Memory import LTM0
from architecture import WHERE_WIRES, WHEN_WIRES
from Meaning import ConceptualMeaning
from Understanding import ConceptualField


def test_working_relations_respect_episodic_handles_after_row_and_buffer_writes():
    from Memory import Ideas

    store = Ideas(12, 3, percept_width=12, episodic_concepts=2, relation_capacity=16, address_domain='stm-v1', working=True)
    point = torch.zeros(12)
    store.append_idea(point)
    store.episodic_concepts[0, 0] = 1
    assert store.parts.add(7, 8) == 2
    store.expire()
    store.append_idea(point)
    assert store.parts.add(7, 8) == 1
    store.expire()
    store.append_idea(point)
    column = store.episodic_concepts.clone()
    column[0, 0] = 1
    store.episodic_concepts = column
    assert store.parts.add(7, 8) == 2


def test_query_place_ranks_all_retained_rows_with_one_record_read_and_scores_no_time():
    """A place is an address; a time is not: the rows of one place rank
    alike whatever time they hold, the newest first, and no band of time
    is taken as an address."""
    import inspect
    from EpisodicMemory import recall
    width = 4 + WHERE_WIRES + WHEN_WIRES
    store = LTM0(width, capacity=4, percept_width=width, read_capacity=1, episodic_concepts=1)
    where = torch.eye(WHERE_WIRES)[:2]
    when = torch.eye(WHEN_WIRES)[:2]
    for place, tick in ((0, 0), (0, 1), (1, 0), (1, 1)):
        idea = torch.zeros(width)
        idea[4:store.when_start] = where[place]
        idea[store.when_start:] = when[tick]
        row = store.append_idea(idea)
        assert torch.equal(store.slots[row], idea)
    assert 'when' not in inspect.signature(recall).parameters
    for place in range(2):
        result = recall(store, (), where=where[place], max_records=1)
        assert result['records_scanned'] == 1
        assert result['value'][0]['index'] == 2 * place + 1
    from Extension import ConceptSet, Node
    store.episodic_concepts[0, 0] = 7
    store.episodic_values[0, 0] = 1.
    cue = (Node(ConceptSet(torch.tensor([7]), torch.tensor([[1., 0.]]))),)
    result = recall(store, cue, where=where[0], max_records=1)
    assert result['value'][0]['index'] == 0


def test_selection_keeps_strongest_signed_lanes_and_zero_stores_nothing():
    # The operated set holds each concept's strongest reading on each lane.
    values = torch.tensor([[[[.5, .5], [.1, .1]]],
                           [[[.4, .6], [.7, .8]]],
                           [[[1., 0.], [0., 0.]]]], requires_grad=True)
    where = torch.tensor([[[0., 2.], [3., 7.]]])
    field = ConceptualField(torch.tensor([9, 4, 2]), values, where, where.long(), None)
    ids, signed = select(field, 4, torch.tensor([True]))
    assert ids.tolist() == [[2, 4, 4, 9]]
    torch.testing.assert_close(signed, torch.tensor([[1., -.8, .7, .5]]))
    assert not signed.requires_grad
    empty = select(field, 0, torch.tensor([True]))
    assert all(value.shape[1] == 0 for value in empty)
    absent = select(field, 4, torch.tensor([False]))
    assert (absent[0] == -1).all() and not absent[1].any()


def test_episode_columns_compact_keep_prior_entries_and_load_empty_entries():
    from EpisodicMemory import write
    from clock_fixtures import install
    # Four wires of what and the percept band, all of it the percept.
    width = 4 + WHERE_WIRES + WHEN_WIRES
    store = LTM0(width, capacity=4, percept_width=width, episodic_concepts=2)
    owner = SimpleNamespace()
    model = install(SimpleNamespace(_episode_counts=dict(written=0)))
    model._open_sentence_slot = 0
    model._sentence_episodes = {0: (torch.tensor([[2, -1], [7, -1]]),
        torch.tensor([[-.6, 0.], [.8, 0.]]))}
    owner._model = model
    store._concept_owner = lambda: owner
    # Compaction only needs MTM's forgetting callback for an isolated store.
    from Memory import MediumTermMemory
    owner.mtm = MediumTermMemory()
    meaning = ConceptualMeaning.from_description(torch.ones(width))
    for b in range(2):
        row = store.append_meaning(meaning)
        write(store, row, tuple(value[b] for value in model._sentence_episodes[0]))
    first = tuple(getattr(store, name)[0].clone() for name in
                  ('episodic_concepts', 'episodic_values'))
    model._sentence_episodes[0][1].zero_()
    repeated = store.append_meaning(meaning)
    write(store, repeated, tuple(value[0] for value in model._sentence_episodes[0]))
    assert repeated == 2
    assert all(torch.equal(getattr(store, name)[0], value) for name, value in zip(
        ('episodic_concepts', 'episodic_values'), first))
    store.compact_rows([1])
    assert store.episodic_concepts[0].tolist() == [7, -1]
    assert (store.episodic_concepts[1:] == -1).all()
    assert not store.episodic_values[1:].any()
    saved = store.state_dict()
    saved['episodic_concepts'].fill_(-1)
    saved['episodic_values'].zero_()
    restored = LTM0(width, capacity=4, percept_width=width, episodic_concepts=2)
    restored.load_state_dict(saved)
    assert (restored.episodic_concepts == -1).all() and not restored.episodic_values.any()
    assert int(restored.truth_schema) == 19


def test_content_query_retains_entries_in_requesting_stm_and_preserves_perception(tmp_path, monkeypatch):
    from test_item20_round7_time import native
    from reading_fixtures import read_in_source_order, take_named_rules
    from Queries import ThoughtLTMCapability
    from QueryWork import QueryWorkBudget
    from SentenceField import knowing
    # The one-word fixture repeated non for 31 rounds before the query.
    model = native(tmp_path, monkeypatch, rules='look symbolize interpret', episodic_concepts=4)
    from taught_cut import install, taught_cut
    install(model, taught_cut())
    read_in_source_order(model, monkeypatch)
    take_named_rules(model, monkeypatch, ('interpret',))
    owner, store = model._concept_owner(), model.symbolSpace.ltm_store
    committed = {}
    written_times = {}
    written_bands = {}
    from reading_fixtures import wrap_ltm_method
    def record(write, target):
        def recorded(clause, **kwargs):
            tick = model.present()
            row = write(clause, **kwargs)
            if isinstance(row, int) and kwargs.get('stream', -1) >= 0:
                committed[kwargs['stream']] = row
                written_times[kwargs['stream']] = tick
                written_bands[row] = target.entry_time(row).clone()
            return row
        return recorded
    wrap_ltm_method(store, 'write_clause', record, monkeypatch)
    commit = model._commit_sentence
    def after_thought(*args, **kwargs):
        model._advance_when_time()
        return commit(*args, **kwargs)
    monkeypatch.setattr(model, '_commit_sentence', after_thought)
    try:
        # MTM nominates a form on recurrence (sigma-pi §21, rule 20).
        from nomination_fixtures import nominated_forms
        nominated_forms(model, ['alpha', 'beta'])
        with torch.no_grad():
            source = model.inputSpace.prepInput(['alpha', 'beta'])
            # Store an earlier episode per concept so content recall finds a prior row when the latest is held in STM.
            model.forward(source)
            model.forward(source)
        indices = [committed[b] for b in (0, 1)]
        assert all(bool((store.episodic_concepts[index] >= 0).any()) for index in indices)
        assert indices[0] != indices[1]
        row = indices[0]
        # The idea carries its own time band. Subsequent writes and clock
        # advances must preserve the original episode as well as the latest.
        assert len(written_bands) >= 4
        for index, band in written_bands.items():
            torch.testing.assert_close(store.entry_time(index), band, atol=0, rtol=0)
        assert written_times[0] >= model._sentence_ticks[0]
        from ThoughtChunks import held
        from ThoughtReferences import bindings
        from EpisodicMemory import entry_set
        before, field = owner._percept_field, knowing(model)
        old_other = held(owner.stm, 1)
        from ThoughtSnapshot import ThoughtSnapshot
        trial = ThoughtSnapshot(model)
        # The query's key is the top of STM's stack (sigma-pi §21, rule 60):
        # the kept idea, with its entry, is taken up as a thought's focus.
        from ThoughtChunks import put
        from Extension import Node
        from dataclasses import replace
        put(owner.stm, replace(store.meaning_of(row), extension=(Node(entry_set(store, row)),)), row=0)
        query = ThoughtLTMCapability(store=weakref.ref(store), equal=lambda *args: 0., tau_id=.9, row=0)
        # The addresses in use as the recall files its ideas.
        from Memory import STMChunks as chunks
        state = owner.stm.state
        taken = {tuple(stamp) for live, stamp in zip((state[chunks.READ][0] > 0).tolist(),
                                                     state[chunks.WHEN][0].tolist()) if live}
        found = query.recall(model._last_sentence_understanding.understanding_field,
            max_records=store.capacity, work=QueryWorkBudget(2048))
        assert found['frames'] and found['value'] is None
        recalled = owner._percept_field
        assert recalled is before
        torch.testing.assert_close(knowing(model).evidence, field.evidence, rtol=0, atol=0)
        views = {bindings(value).get('_rule_row'): (when, value) for when, value in held(owner.stm, 0)}
        for frame in found['frames']:
            when, value = views[frame['occurrence']]
            # A recalled idea keeps its source's time on its wires. That time
            # is its STM address too, unless another idea is held there: both
            # streams' sentences were written at one instant.
            time = tuple(frame['time'].tolist())
            assert when not in taken and (when == time or time in taken)
            state = owner.stm.state
            address = int(chunks.locate(state, when, band=chunks.WHEN)[0])
            wires = state[chunks.BUFFER][0, address, store.when_start:store.when_start + 4]
            torch.testing.assert_close(wires, frame['time'].to(wires), rtol=0, atol=0)
            original = entry_set(store, frame['index'])
            torch.testing.assert_close(value.extension[0].field.ids, original.ids, rtol=0, atol=0)
            torch.testing.assert_close(value.extension[0].field.values, original.values, rtol=0, atol=0)
        for (when, value), (old_when, old_value) in zip(held(owner.stm, 1), old_other, strict=True):
            assert when == old_when
            torch.testing.assert_close(value.roles, old_value.roles, rtol=0, atol=0)
        trial.restore(effects_only=True)
        assert {bindings(value).get('_rule_row') for _,value in held(owner.stm, 0)} == set(views)
        torch.testing.assert_close(knowing(model).evidence, field.evidence)
        with torch.no_grad():
            source = model.inputSpace.prepInput(['beta', 'alpha'])
            model.forward(source)
        assert owner._percept_field is not recalled
        assert (owner._percept_field.when[..., 0] == model._sentence_ticks[0]).all()
    finally:
        model.End()


def test_unlocated_thought_does_not_constrain_content_recall():
    from EpisodicMemory import stm_address
    from Memory import ParseFrontier as C
    tree = C.empty(1, 2, 8)
    tree, _ = C.deposit(tree, torch.ones(1, 8), torch.tensor([True]), where=(-1.,) * WHERE_WIRES)
    assert C.at(tree).item() >= 0
    assert stm_address(SimpleNamespace(state=tree), 0) == {}
