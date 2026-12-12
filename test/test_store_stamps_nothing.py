"""The store writes no time over an idea: a stored row is the intension it
was given (doc/plans/2026-12-11-time-proprioception-and-implicit-raising.md,
rulings 6 and 7, acceptance check 1)."""
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "bin") not in sys.path:
    sys.path.insert(0, str(ROOT / "bin"))


WIDTH, PERCEPT = 24, 20


def _clocked(store, tick):
    """A present on the store, as the model that owns one gives it."""
    present = [tick]
    object.__setattr__(store, '_model_present', lambda: present[0])
    return present


def _ltm():
    from Memory import LongTermMemory
    return LongTermMemory(nDim=WIDTH, capacity=16, percept_width=PERCEPT, relation_capacity=32)


def _idea(store, tick=None):
    """An idea with content on every wire; its time wires hold the code of
    ``tick``, or nothing."""
    from RowTime import encoder
    point = torch.rand(WIDTH) + .1
    start = store.when_start
    assert start is not None
    point[start:start + 4] = 0. if tick is None else encoder().encode(tick).float()
    return point


@pytest.mark.parametrize('made', [3, None])
def test_a_delayed_write_stores_the_intension_it_was_given(made):
    """The idea is made at one tick, its write is queued at another and
    applied at a third: the row is the idea, wire for wire."""
    from RowTime import encoder
    store = _ltm()
    present = _clocked(store, 5)
    point = _idea(store, made)
    supplied = point.clone()
    with store.read_only_sentence():
        assert store.append_idea(point, trust=.5) is None
        assert len(store) == 0 and len(store.pending_writes) == 1
    present[0] = 41
    assert store.flush_pending_writes() == 1 and len(store) == 1
    assert torch.equal(store.slots[0], supplied)
    start = store.when_start
    for tick in (5, 41):
        assert not torch.equal(store.slots[0, start:start + 4], encoder().encode(tick).float())
    assert torch.equal(point, supplied)


@pytest.mark.parametrize('made', [3, None])
def test_an_immediate_write_stores_the_intension_it_was_given(made):
    store = _ltm()
    _clocked(store, 17)
    point = _idea(store, made)
    row = store.append_idea(point, trust=.5)
    assert torch.equal(store.slots[row], point)
    assert store.row_by_content(point) == row
    later = point.clone()
    later[store.when_start] += .25
    # The whole intension is the row: another time is another idea.
    assert store.row_by_content(later) is None


def test_ideas_made_at_different_times_keep_their_own_time_in_one_flush():
    from RowTime import encoder
    store = _ltm()
    present = _clocked(store, 9)
    points = [_idea(store, tick) for tick in (2, 6)]
    with store.read_only_sentence():
        for point in points:
            store.append_idea(point, trust=.5)
    present[0] = 30
    store.flush_pending_writes()
    start = store.when_start
    for row, (point, tick) in enumerate(zip(points, (2, 6))):
        assert torch.equal(store.slots[row], point)
        assert torch.equal(store.slots[row, start:start + 4], encoder().encode(tick).float())


def test_a_working_store_and_a_retained_row_hold_the_idea_as_given():
    from Memory import Ideas
    store = _ltm()
    _clocked(store, 12)
    working = Ideas(WIDTH, capacity=8, percept_width=PERCEPT, relation_capacity=32,
                    address_domain='stm-v1', working=True)
    point = _idea(store, 4)
    held = working.append_idea(point, trust=.5)
    assert torch.equal(working.slots[held], point)
    rows = torch.tensor([held])
    kept = store.retain_idea_batch([(working, rows, working.row_names[rows], working.referent[rows])])
    assert len(kept) == 1 and torch.equal(store.slots[int(kept[0])], point)


def test_a_grounded_record_writes_its_point_and_no_time():
    from GroundedSequence import record
    store = _ltm()
    _clocked(store, 23)
    point = _idea(store)
    name = record(store, point, None)
    row = store.index_of_row(name)
    assert torch.equal(store.slots[row], point)
    assert not bool(store.time[row].any())


def test_nothing_writes_or_decodes_a_row_time():
    """The removed design leaves no entry point behind."""
    import RowTime
    import MetalNumerics
    for name in ('write_time', 'read_time', 'present_stamp', 'present_code', 'compared', 'how_far_back', '_rotate'):
        assert not hasattr(RowTime, name), name
    assert not hasattr(MetalNumerics, 'clock_code')
    import inspect
    from Memory import LongTermMemory
    assert 'when' not in inspect.signature(LongTermMemory.recall_intension).parameters


def test_recall_matches_a_temporal_cue_through_the_whole_intension():
    """Two ideas alike but for their time: a cue that holds one's time
    finds that one, with no band of time scored on its own."""
    from RowTime import encoder
    store = _ltm()
    _clocked(store, 50)
    start = store.when_start
    early = _idea(store, 1)
    late = early.clone()
    late[start:start + 4] = encoder().encode(40_000).float()
    rows = [store.append_idea(point, trust=.5) for point in (early, late)]
    for point, row in zip((early, late), rows):
        scores, found = store.recall_intension(point, top_k=2)
        assert int(found[0]) == row and float(scores[0]) > float(scores[1])
