"""A checkpoint records completed sentences, even when a lane rewinds."""
from types import SimpleNamespace

import pytest

from data import SentenceStreamDataset
from test_item10_sentence_bricks import _install_space_cut
from test_item11_joint_candidates import student


@pytest.mark.parametrize('width', [1, 2, 4])
def test_plain_sentence_resume(tmp_path, monkeypatch, width):
    texts = list('abcdefghijklmnop')
    seen = []
    batches = []

    def create():
        model = student()
        model.environment.teacher = None
        model.sentences_per_brick = width
        _install_space_cut(monkeypatch, model)
        data = model.inputSpace.data
        data.train_input = texts
        monkeypatch.setattr(data, 'has_supervised_outputs', False)
        monkeypatch.setattr(data, 'data_loader', lambda *a, **kw: SimpleNamespace(
            dataset=SentenceStreamDataset(texts, 2)))

        def consume(**kw):
            rows = kw['source_rows']
            seen.append(rows)
            batches.append(kw["batchNum"])
            if width > 1:
                model._last_stream_completed = [len(rows[0]), 1]
            return None, None

        monkeypatch.setattr(model, 'runBatch', consume)
        return model

    path = str(tmp_path / 'progress.ckpt')
    model = create()
    try:
        model.runEpoch(optimizer=object(), batchSize=2, max_batches=1)
        assert seen == [[list(range(width)), list(range(8, 8 + width))]]
        model.save_weights(path)
        model.runEpoch(optimizer=object(), batchSize=2, max_batches=1)
        uninterrupted = seen.pop()
        next_batch = batches.pop()
    finally:
        model.End()
    model = create()
    try:
        assert model.load_weights(path, require_match=True)
        model.runEpoch(optimizer=object(), batchSize=2, max_batches=1)
        assert (seen[1], batches[1]) == (uninterrupted, next_batch)
        assert seen[1] == [list(range(width, 2 * width)), list(range(9, 9 + width))]
    finally:
        model.End()


def test_legacy_tick_count_cannot_reconstruct_stream_bricks(monkeypatch):
    model = student()
    try:
        _install_space_cut(monkeypatch, model)
        data = model.inputSpace.data
        data.train_input = list('abcdef')
        monkeypatch.setattr(data, 'has_supervised_outputs', False)
        monkeypatch.setattr(data, 'data_loader', lambda *a, **kw: SimpleNamespace(
            dataset=SentenceStreamDataset(data.train_input, 1)))
        model.sentences_per_brick = 2
        model.environment.resume_batches_to_skip = 1
        with pytest.raises(ValueError, match='without lane positions'):
            model.runEpoch(optimizer=object(), batchSize=1, max_batches=1)
    finally:
        model.End()


def test_cursor_owns_positions_and_checks_layout():
    texts = ['a', '', 'c', 'd', 'e', 'f', 'g', 'h']
    ds = SentenceStreamDataset(texts, 2)
    brick = ds.sentence_stream_brick(2, word_counter=len)
    ds.rewind_stream_brick(brick, [2, 0])
    saved = ds.cursor_state()
    expected = ds.sentence_stream_brick(2, word_counter=len).all_sources
    assert saved['steps'] == [3, 0]
    restored = SentenceStreamDataset(texts, 2)
    restored.restore_cursor(saved)
    assert restored.sentence_stream_brick(2, word_counter=len).all_sources == expected == [[3], [4, 5]]
    assert saved['steps'] == [3, 0]
    with pytest.raises(ValueError, match='layout'):
        SentenceStreamDataset(texts, 1).restore_cursor(saved)
    with pytest.raises(ValueError, match='positions'):
        restored.restore_cursor(dict(saved, steps=[5, 0]))


def test_byte_and_trial_checkpoints_keep_tick_replay():
    for slab in (None, 2):
        ds = SentenceStreamDataset(['abcd', 'efgh'], 1, slab_bytes=slab)
        ds.next_tick()
        assert ds.cursor_state() is None
