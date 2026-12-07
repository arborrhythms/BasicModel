"""A completed VP can condition the next application with its object in scope."""
import pytest

from chunk_fixtures import record
from reading_fixtures import application
from test_clause_acceptance import SentenceFixture


@pytest.mark.parametrize(('subject', 'obj'), [('cat', 'dog'), ('dog', 'cat')])
def test_native_journal_keeps_both_curried_participants(monkeypatch, subject, obj):
    fixture = SentenceFixture(monkeypatch)
    tree = application(application('chase', obj), subject)
    entry, _, _ = record(fixture, tree, names=('cat', 'dog'))
    _, object_handle, subject_handle = entry.identity_leaves.tolist()
    assert object_handle > 0 and subject_handle > 0 and object_handle != subject_handle
    assert entry.identity_actions[-1, 1:4].tolist() == [
        subject_handle, object_handle, fixture.words['chase'][1]]
    active_events = (entry.identity_actions[:, 5] > 0) & (entry.timeline_actions[:, 3] == 0)
    assert active_events.nonzero().flatten().tolist() == [len(entry.actions) - 1]
