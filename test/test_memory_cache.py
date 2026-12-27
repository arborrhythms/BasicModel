"""MTM answers a brick; LTM's idea rows are read and written at its break."""
import copy
import sys
from pathlib import Path

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'bin'))


class Touches(TorchDispatchMode):
    """Counts the operations that take a column of ``store``."""

    def __init__(self, store):
        super().__init__()
        self.own = {getattr(store, name).untyped_storage().data_ptr() for name in store.columns}
        self.count = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        for value in tree_leaves((args, kwargs or {})):
            if (isinstance(value, torch.Tensor) and value.layout == torch.strided and value.numel()
                    and value.untyped_storage().data_ptr() in self.own):
                self.count += 1
        return func(*args, **(kwargs or {}))


@pytest.fixture(scope='module')
def built():
    from data import Data
    from Models import BaseModel
    model, _ = BaseModel.from_config(str(ROOT / 'data/MM_early.xml'), data=Data())
    return model


@pytest.fixture
def model(built):
    mtm = built._concept_owner().mtm
    built.ltm.reset()
    mtm.restore(None)
    object.__setattr__(mtm, 'idea_cache', None)
    rows = mtm.resident_rows
    yield built
    mtm.resident_rows = rows
    object.__setattr__(mtm, 'idea_cache', None)
    built.ltm.reset()


def resident(model, rows=None):
    mtm = model._concept_owner().mtm
    if rows is not None:
        mtm.resident_rows = rows
        object.__setattr__(mtm, 'idea_cache', None)
    return mtm


def ideas(store, count):
    points = torch.nn.functional.normalize(torch.randn(count, store.nDim), dim=-1)
    names = []
    for point in points:
        names.append(store.row_name(store.append_idea(point, trust=.5)))
    return points, names


def owners(model):
    owner = model._concept_owner()
    return (model.symbolSpace.ltm_store, owner._closed_clause_store(),
            model.ltm.parts._occurrence_store(), model.ltm.parts._ltm_write_owner())


def test_a_brick_touches_no_idea_row_of_ltm_and_publishes_at_its_break(model):
    durable, mtm = model.ltm, resident(model)
    old, held = ideas(durable, 3)
    with mtm.resident_ideas(model):
        store = model.symbolSpace.ltm_store
        assert store is not durable and all(owner is store for owner in owners(model))
        with Touches(durable) as touched:
            new, written = ideas(store, 2)
            _, found = store.recall_intension(old[1], top_k=1)
            assert store.row_name(found[0]) == held[1]
            _, found = store.recall_intension(new[1], top_k=1)
            assert store.row_name(found[0]) == written[1]
        assert touched.count == 0
        assert len(durable) == 3
    assert all(owner is durable for owner in owners(model))
    assert [durable.row_name(row) for row in range(5)] == held + written
    assert torch.equal(durable.slots[:5].cpu(), torch.cat((old, new)))
    assert durable._names_issued_value() == written[-1]


def test_a_refused_brick_leaves_nothing_in_ltm(model):
    durable, mtm = model.ltm, resident(model)
    _, held = ideas(durable, 3)
    before = {name: getattr(durable, name).clone() for name in durable.columns}
    relations = durable.parts.indices().tolist()
    with pytest.raises(FloatingPointError):
        with mtm.resident_ideas(model):
            store = model.symbolSpace.ltm_store
            _, written = ideas(store, 2)
            store.parts.add_transition(held[-1], written[0])
            mtm.open(('ltm', store.address_domain, written[1]), kind=None, when=0,
                     value=store.slots[4])
            store.trust[0] = -1.
            raise FloatingPointError('refused')
    assert all(owner is durable for owner in owners(model))
    assert len(durable) == 3
    for name, column in before.items():
        assert torch.equal(getattr(durable, name), column), name
    assert durable.parts.indices().tolist() == relations
    assert mtm.token_of(('ltm', durable.address_domain, written[1])) is None
    with mtm.resident_ideas(model):
        store = model.symbolSpace.ltm_store
        assert len(store) == 3 and float(store.trust[0]) == .5
        _, again = ideas(store, 1)
    assert again[0] not in written


def test_a_query_gathers_its_match_for_the_next_brick(model):
    durable, mtm = model.ltm, resident(model, 16)
    points, names = ideas(durable, 64)
    with mtm.resident_ideas(model):
        store = model.symbolSpace.ltm_store
        assert len(store) == 8
        absent = next(i for i, name in enumerate(names) if store.index_of_row(name) is None)
        score, _ = store.recall_intension(points[absent], top_k=1)
        assert not float(score[0]) > .99
    assert mtm.idea_cache.last['gathered'] > 0
    with mtm.resident_ideas(model):
        store = model.symbolSpace.ltm_store
        score, row = store.recall_intension(points[absent], top_k=1)
        assert store.row_name(row[0]) == names[absent]
        assert float(score[0]) == pytest.approx(1., abs=1e-5)
    assert len(durable) == 64


def test_an_absent_address_is_gathered_with_the_ideas_it_is_made_of(model):
    from Memory import OCCURRENCE
    durable, mtm = model.ltm, resident(model, 16)
    _, names = ideas(durable, 64)
    durable.parts.add((OCCURRENCE, names[1]), (OCCURRENCE, names[0]), truth_plus=1., position=0)
    durable.activity[:2] = 0.
    with mtm.resident_ideas(model):
        store = model.symbolSpace.ltm_store
        assert store.index_of_row(names[0]) is None and store.index_of_row(names[1]) is None
    with mtm.resident_ideas(model):
        store = model.symbolSpace.ltm_store
        assert store.operands_of(store.index_of_row(names[0]))[0] == store.index_of_row(names[1])


def test_what_mtm_refers_to_stays_resident_and_evicted_rows_stay_in_ltm(model):
    durable, mtm = model.ltm, resident(model, 16)
    points, names = ideas(durable, 1)
    mtm.open(('ltm', durable.address_domain, names[0]), kind=None, when=0, value=durable.slots[0])
    durable.activity[0] = 0.
    for _ in range(10):
        with mtm.resident_ideas(model):
            store = model.symbolSpace.ltm_store
            assert store.index_of_row(names[0]) is not None
            made, written = ideas(store, 6)
            points, names = torch.cat((points, made)), names + written
    assert len(durable) == 61 and len(mtm.idea_cache.store) < 61
    assert [durable.row_name(row) for row in range(61)] == names
    assert torch.equal(durable.slots[:61].cpu(), points)


def test_changes_to_resident_rows_and_removals_reach_ltm(model):
    durable, mtm = model.ltm, resident(model, 16)
    _, names = ideas(durable, 64)
    with mtm.resident_ideas(model):
        store = model.symbolSpace.ltm_store
        kept, dropped = store.row_name(0), store.row_name(1)
        store.activity[0] = .75
        store.compact_rows([row for row in range(len(store)) if row != 1])
    assert float(durable.activity[durable.index_of_row(kept)]) == .75
    assert durable.index_of_row(dropped) is None and len(durable) == 63


def test_a_change_made_between_bricks_is_seen_by_the_next(model):
    durable, mtm = model.ltm, resident(model)
    _, names = ideas(durable, 4)
    with mtm.resident_ideas(model):
        pass
    durable.compact_rows([0, 2, 3])
    _, more = ideas(durable, 1)
    with mtm.resident_ideas(model):
        assert model.symbolSpace.ltm_store._occupied_names()[2] == [names[0], names[2], names[3], *more]


def test_a_brick_cannot_write_more_than_ltm_can_take(model):
    durable, mtm = model.ltm, resident(model, 16)
    size, durable.capacity = durable.capacity, 10
    try:
        ideas(durable, 9)
        with pytest.raises(OverflowError):
            with mtm.resident_ideas(model):
                ideas(model.symbolSpace.ltm_store, 2)
        assert len(durable) == 9
    finally:
        durable.capacity = size


def test_reads_journalled_around_a_brick_count_for_ltms_rows(model):
    from MemoryActivity import accessed, trial_activity
    durable, mtm = model.ltm, resident(model, 16)
    _, names = ideas(durable, 64)
    seen = []

    @trial_activity(commit=True)
    def asked():
        with mtm.resident_ideas(model):
            store = model.symbolSpace.ltm_store
            seen.append(store.row_name(5))
            accessed(store, 5)

    before = durable.activity.clone()
    asked()
    row = durable.index_of_row(seen[0])
    assert float(durable.activity[row]) > float(before[row])
    assert int((durable.activity != before).sum()) == 1


def test_a_copied_model_reads_its_own_ltm(model):
    mtm = resident(model)
    ideas(model.ltm, 2)
    with mtm.resident_ideas(model):
        pass
    cache, other = mtm.idea_cache, copy.deepcopy(model)
    assert mtm.idea_cache is cache
    held = other._concept_owner().mtm
    assert held is not mtm and held.idea_cache is None
    with held.resident_ideas(other):
        ideas(other.symbolSpace.ltm_store, 1)
    assert len(other.ltm) == 3 and len(model.ltm) == 2


def test_cache_rebinds_after_durable_capacity_changes(model):
    durable, mtm = model.ltm, resident(model, 16)
    _, names = ideas(durable, 2)
    before = durable.capacity
    try:
        for capacity in (16, 8, 16):
            durable.capacity = capacity
            with mtm.resident_ideas(model):
                store = model.symbolSpace.ltm_store
                assert store.slots.shape[0] == capacity
                assert store._occupied_names()[2] == names
            assert all(owner is durable for owner in owners(model))
    finally:
        durable.capacity = before


def test_commit_maps_new_source_events_but_rejection_cannot_replace_them(model):
    durable, mtm = model.ltm, resident(model, 16)
    with mtm.resident_ideas(model):
        store = model.symbolSpace.ltm_store
        _, new = ideas(store, 1)
        store._source_event_of_row = {0: 'committed'}
    at = durable.index_of_row(new[0])
    assert durable._source_event_map['committed'] == [at]
    with pytest.raises(ValueError, match='reject'):
        with mtm.resident_ideas(model):
            model.symbolSpace.ltm_store._source_event_of_row = {0: 'refused'}
            raise ValueError('reject')
    assert durable._source_event_of_row[at] == 'committed'
    assert 'refused' not in durable._source_event_map


def test_pending_percept_without_durable_symbol_does_not_displace_a_reference(model, monkeypatch):
    durable, mtm = model.ltm, resident(model, 16)
    points, names = ideas(durable, 64)
    monkeypatch.setitem(durable.__dict__, '_percept_openings',
                        {0: (1, points[0], names[0]), 1: (2, points[1], None)})
    with mtm.resident_ideas(model):
        store = model.symbolSpace.ltm_store
        assert len(store) == 8
        assert store.index_of_row(names[0]) is not None
