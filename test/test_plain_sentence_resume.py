"""A checkpoint records completed sentences, even when a lane rewinds."""
from functools import partial
from types import SimpleNamespace

import pytest
import torch

from data import SentenceStreamDataset
from test_item10_sentence_bricks import _install_space_cut
from test_item11_joint_candidates import student


@pytest.mark.parametrize('width', [1, 2, 4])
def test_plain_sentence_resume(tmp_path, monkeypatch, width):
    texts = list('abcdefghijklmnop')
    seen = []
    batches = []
    rings = []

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
            replay = getattr(model, '_packed_replay', None)
            if replay is not None:
                # A multi-sentence brick is read from the sentence ring,
                # which a brick leaves only by its stream receipt: the
                # pump's count of the sentences each lane completed,
                # delivered with the brick's packet.
                rings.append(replay)
                packet = model.environment.packet
                completed = torch.tensor([len(lane) for lane in rows])
                with packet.brick(len(rows), completed.device):
                    replay.propose(completed, packet, partial(setattr, model, '_last_stream_completed'))
            return None, None

        monkeypatch.setattr(model, 'runBatch', consume)
        return model

    path = str(tmp_path / 'progress.ckpt')
    model = create()
    try:
        model.runEpoch(optimizer=object(), batchSize=2, max_batches=1)
        # Each lane opens at its own start with whole sentences in order,
        # as many as the brick's schedule admits, at most its width.
        first, = seen
        assert [lane[0] for lane in first] == [0, 8]
        assert all(lane == list(range(lane[0], lane[0] + len(lane))) and 1 <= len(lane) <= width
                   for lane in first)
        assert bool(rings) == (width > 1)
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
        # The reloaded cursor resumes each lane at the sentence after its
        # last completed one.
        assert [lane[0] for lane in seen[1]] == [lane[-1] + 1 for lane in first]
        assert all(lane == list(range(lane[0], lane[0] + len(lane))) for lane in seen[1])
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
