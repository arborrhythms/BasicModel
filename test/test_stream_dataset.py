"""Tests for the streaming sentence-batch DataLoader path."""
import time

import pytest
import torch

from data import SentenceStreamDataset


def test_contiguous_streams_basic():
    """B contiguous slabs: at step t, batch[b] == sentences[b*L + t]."""
    sentences = [f"s{i}" for i in range(20)]  # 20 sentences
    B = 4                                      # 4 streams of length 5
    ds = SentenceStreamDataset(sentences, num_streams=B)

    batches = list(iter(ds))
    assert len(batches) == 5, "each stream has 20 // 4 == 5 steps"

    for t, batch in enumerate(batches):
        assert len(batch) == B
        for b in range(B):
            expected = sentences[b * 5 + t]
            assert batch[b] == expected, (
                f"step {t} row {b}: got {batch[b]!r}, "
                f"expected {expected!r} (stream {b} position {t})"
            )


def test_truncates_tail_when_not_divisible():
    """If len(sentences) % B != 0, trailing remainder is dropped."""
    sentences = [f"s{i}" for i in range(23)]  # 23 sentences
    B = 4                                      # stream_len = 5, drop last 3
    ds = SentenceStreamDataset(sentences, num_streams=B)
    batches = list(iter(ds))
    assert len(batches) == 5
    assert batches[-1][-1] == "s19"


def test_empty_sentences_raises():
    with pytest.raises(ValueError):
        SentenceStreamDataset([], num_streams=4)


def test_num_streams_larger_than_sentences_raises():
    with pytest.raises(ValueError):
        SentenceStreamDataset(["a", "b", "c"], num_streams=4)


def test_dataloader_prefetch_preserves_stream_order():
    """Wrapping in DataLoader with num_workers=0 and batch_size=None yields
    the same per-stream order as direct iteration."""
    from torch.utils.data import DataLoader

    sentences = [f"doc_{i:04d}" for i in range(40)]
    B = 8  # stream_length = 5
    ds = SentenceStreamDataset(sentences, num_streams=B)
    loader = DataLoader(ds, batch_size=None, num_workers=0)

    batches = list(loader)
    assert len(batches) == 5
    for t, batch in enumerate(batches):
        for b in range(B):
            assert batch[b] == f"doc_{b * 5 + t:04d}"


def test_tick_prefetcher_preserves_exhaustion_after_full_queue():
    """A full bounded queue must not discard the terminal sentinel.

    The consumer can spend longer than a second in one accelerator brick.
    Exhaustion therefore has to wait for queue space rather than timing out
    once and leaving the next consumer read blocked forever.
    """
    from Models import BasicModel

    class TwoTickCursor:
        def __init__(self):
            self.index = 0
            self.last_source_indices = None

        def all_done(self):
            return self.index >= 2

        def next_tick(self):
            value = self.index
            self.last_source_indices = [value]
            self.index += 1
            return value

    prefetcher = BasicModel._TickPrefetcher(
        TwoTickCursor(), queue_size=2)
    try:
        # Let both data slots fill and outlive the retired one-second
        # sentinel attempt before the consumer frees either slot.
        time.sleep(1.2)
        assert prefetcher.next() == (0, [0])
        assert prefetcher.next() == (1, [1])
        assert prefetcher.next() is None
    finally:
        prefetcher.close()


def test_sentence_streams_preserve_row_chronology_and_whole_sentences():
    """Sentence cursor emits one complete chronological sentence per row without splitting or clipping."""
    sentences = [
        f"r{row}_t{time} " + " ".join(["w"] * (time + 1))
        for row in range(2) for time in range(5)
    ]
    ds = SentenceStreamDataset(sentences, num_streams=2, document_ids=[0] * 5 + [1] * 5)

    def words(value):
        return len(str(value).split())

    seen = [[], []]
    while not ds.all_done():
        rows, outputs, hard_eos = ds.next_tick(max_words=9, word_counter=words)
        assert outputs is None
        for b, sentence in enumerate(rows):
            assert words(sentence) <= 9
            seen[b].append(sentence)
        assert hard_eos == [
            len(seen[b]) == ds.stream_length for b in range(2)]

    assert seen[0] == sentences[:5]
    assert seen[1] == sentences[5:10]


def test_sentence_stream_progress_tracks_consumed_sentences():
    ds = SentenceStreamDataset(
        ["a", "b", "c", "d", "e", "f"], num_streams=2)
    assert ds.progress() == 0.0
    rows, _, _ = ds.next_tick(
        max_words=2, word_counter=lambda value: len(value.split()))
    assert rows == ["a", "d"]
    assert ds.progress() == pytest.approx(2 / 6)
    ds.next_tick(max_words=2, word_counter=lambda value: len(value.split()))
    assert ds.progress() == pytest.approx(4 / 6)
    ds.next_tick(max_words=2, word_counter=lambda value: len(value.split()))
    assert ds.progress() == 1.0


def test_sentence_stream_refuses_one_oversized_sentence():
    ds = SentenceStreamDataset(
        ["one two three four", "ok"], num_streams=1)
    with pytest.raises(ValueError, match="refusing to clip"):
        ds.next_tick(max_words=3, word_counter=lambda value: len(value.split()))


def test_sentence_stream_skips_zero_word_separators_in_place():
    ds = SentenceStreamDataset(
        ["first", "   ", "second", "\n", "third"], num_streams=1, document_ids=[0] * 5)
    counter = lambda value: len(value.split())
    rows, _, hard = ds.next_tick(max_words=2, word_counter=counter)
    assert rows == ["first"]
    assert hard == [False]
    rows, _, hard = ds.next_tick(max_words=2, word_counter=counter)
    assert rows == ["second"]
    assert hard == [False]
    rows, _, hard = ds.next_tick(max_words=2, word_counter=counter)
    assert rows == ["third"]
    assert hard == [True]


def test_sentence_stream_respects_raw_byte_capacity():
    ds = SentenceStreamDataset(
        ["aaaa", "bbbbbbbbbb"], num_streams=1)
    rows, _, _ = ds.next_tick(
        max_words=10, word_counter=lambda value: 1, max_bytes=9)
    assert rows == ["aaaa"]
    with pytest.raises(ValueError, match="byte capacity"):
        ds.next_tick(max_words=10, word_counter=lambda value: 1, max_bytes=9)


def test_sentence_stream_respects_document_boundaries_for_hard_eos():
    ds = SentenceStreamDataset(
        ["doc0 s0", "doc0 s1", "doc1 s0"], num_streams=1, document_ids=[0, 0, 1])
    rows, _, hard = ds.next_tick(max_words=10, word_counter=lambda value: 1)
    assert rows == ["doc0 s0"] and hard == [False]
    rows, _, hard = ds.next_tick(max_words=10, word_counter=lambda value: 1)
    assert rows == ["doc0 s1"] and hard == [True]
    rows, _, hard = ds.next_tick(max_words=10, word_counter=lambda value: 1)
    assert rows == ["doc1 s0"] and hard == [True]
    assert ds.all_done()


def test_loadshards_preserves_order(tmp_path, monkeypatch):
    """loadShards keeps documents in canonical shard order so the streaming
    DataLoader can produce contiguous per-row streams."""
    import data as data_mod

    docs = [f"d{i}" for i in range(100)]
    monkeypatch.setattr(
        data_mod, "iter_documents",
        lambda paths, max_docs=None: iter(docs),
    )
    monkeypatch.setattr(
        data_mod, "get_shard_paths",
        lambda d, num_shards=1, random_select=False:
            ["fake_shard.parquet"],
    )

    td = data_mod.Data()
    td.loadShards(num_shards=1, max_docs=100, shard_dir=str(tmp_path))

    # Document-safe 8/1/1 blocks: train retains canonical order while doc 8
    # and doc 9 are held out, so no document can cross a split boundary.
    assert td.train_input[:10] == [
        "d0", "d1", "d2", "d3", "d4", "d5", "d6", "d7", "d10", "d11"]
    assert td.validation_input[:2] == ["d8", "d18"]
    assert td.test_input[:2] == ["d9", "d19"]


def test_loadshards_word_limit_excludes_whole_sentence_without_clipping(
        tmp_path, monkeypatch):
    import data as data_mod

    monkeypatch.setattr(
        data_mod, "iter_documents",
        lambda paths, max_docs=None:
            iter(["one two. one two three. final."]))
    monkeypatch.setattr(
        data_mod, "get_shard_paths",
        lambda d, num_shards=1, random_select=False:
            ["fake_shard.parquet"])

    td = data_mod.Data()
    td.loadShards(
        num_shards=1, max_docs=1, shard_dir=str(tmp_path),
        max_sentence_words=8)

    assert td.train_input == ["one two.", "final."]
    assert "one two three." not in td.train_input
    assert td.source_manifest["max_sentence_words"] == 8


def test_data_loader_uses_train_input_in_order():
    """data_loader(split='train') produces a DataLoader whose batches
    reflect train_input (no re-shuffling) and respect num_streams."""
    import data as data_mod

    td = data_mod.Data()
    td.train_input = [f"s{i}" for i in range(40)]
    td.train_output = [torch.zeros(1) for _ in td.train_input]

    loader = td.data_loader(split="train", num_streams=8, num_workers=0,
                            prefetch_factor=None)
    batches = list(loader)
    assert len(batches) == 5
    # Each batch is (inputs, outputs); inputs is a list of 8 strings.
    inp, _ = batches[0]
    assert list(inp) == [f"s{b * 5}" for b in range(8)]


def test_data_loader_caps_num_streams_to_split_length():
    """batchSize>len(split): num_streams is capped so small eval sets
    still yield one rectangular batch."""
    import data as data_mod

    td = data_mod.Data()
    td.test_input = [f"t{i}" for i in range(4)]
    td.test_output = [torch.zeros(1) for _ in td.test_input]

    loader = td.data_loader(split="test", num_streams=10, num_workers=0)
    batches = list(loader)
    assert len(batches) == 1
    inp, _ = batches[0]
    assert len(list(inp)) == 4


def test_dataset_yields_tensor_slices_for_tensor_input():
    """Tensor-shaped train_input (mnist-style) is fancy-indexed per step
    instead of list-wrapped."""
    import data as data_mod

    td = data_mod.Data()
    td.train_input = torch.arange(40).reshape(10, 4).float()
    td.train_output = torch.arange(10).unsqueeze(1).float()

    loader = td.data_loader(split="train", num_streams=2, num_workers=0)
    batches = list(loader)
    assert len(batches) == 5  # stream_length = 10 // 2
    inp0, out0 = batches[0]
    assert isinstance(inp0, torch.Tensor)
    assert inp0.shape == (2, 4)
    # Stream 0 starts at index 0, stream 1 starts at index 5 (L=5).
    assert torch.equal(inp0[0], td.train_input[0])
    assert torch.equal(inp0[1], td.train_input[5])
    assert out0.shape == (2, 1)


def test_prep_sentence_batch_delegates_to_prepinput():
    """prep_sentence_batch forwards to prepInput via the same instance path
    used in forward(). Uses a proxy object to verify delegation without
    constructing a full InputSpace."""
    import Spaces
    from types import SimpleNamespace

    seen = {}
    def fake_prep(batch):
        seen["batch"] = batch
        return "sentinel"

    proxy = SimpleNamespace(prepInput=fake_prep)
    result = Spaces.InputSpace.prep_sentence_batch(
        proxy, ("s0", "s1", "s2"))
    assert result == "sentinel"
    assert seen["batch"] == ["s0", "s1", "s2"]


# ---------------------------------------------------------------------------
# Codebook.setW activations must not overwrite the codebook Parameter
# ---------------------------------------------------------------------------

def test_codebook_setw_preserves_parameter_against_activation():
    """Stage 4 (doc/plans/2026-05-21-active-payload-retirement.md): the
    original regression — ``setW(activation)`` overwriting the codebook
    Parameter — is now structurally impossible. ``Codebook.setW`` raises
    on per-batch (3-D) tensor writes; the prototype-only contract means
    the Parameter is never multiplexed with batch payload.

    This test pins the new contract:
    1. ``cb.setW(nn.Parameter)`` registers the Parameter.
    2. ``cb.setW(per_batch_3D)`` raises with the spec-pointer message.
    3. ``cb.setW(None)`` preserves the Parameter.
    4. ``cb.getW()`` always returns the prototype Parameter — never a
       per-batch shadow.
    """
    import torch.nn as nn
    import Spaces

    cb = Spaces.Codebook()
    codebook = nn.Parameter(torch.eye(4, 3))
    cb.setW(codebook)
    assert "W" in cb._parameters, "codebook must register as a Parameter"
    saved_shape = list(cb.state_dict()["W"].shape)
    assert saved_shape == [4, 3]

    # Per-batch setW on a Parameter-bearing slot is now a hard error.
    activation = torch.randn(2, 4, 3)
    import pytest as _pytest
    with _pytest.raises(RuntimeError, match="per-batch"):
        cb.setW(activation)

    # The Parameter is still intact (the raise fired before any write).
    assert "W" in cb._parameters
    state = cb.state_dict()
    assert list(state["W"].shape) == [4, 3], (
        f"state_dict W must still be the codebook (shape [4, 3]); "
        f"got {list(state['W'].shape)}")

    # ``setW(None)`` is the cache-clear; it preserves the Parameter
    # (per-batch storage was retired — there's nothing to clear).
    cb.setW(None)
    assert "W" in cb._parameters
    restored = cb.getW()
    assert torch.equal(restored, codebook), (
        "after setW(None) getW() should fall back to the codebook Parameter"
    )


# ---------------------------------------------------------------------------
# toDevice must keep list-of-tensor splits on CPU so DataLoader workers
# can pickle them across process boundaries.
# ---------------------------------------------------------------------------

def test_todevice_keeps_list_of_tensor_outputs_on_cpu():
    """List-of-tensor splits (masked-LM placeholder outputs, per-sentence
    targets) must stay on CPU after ``toDevice()``. Live CUDA tensors
    can't be shipped from a DataLoader worker process back to the main
    process; the workers crash with 'Attempted to send CUDA tensor
    received from another process' when we try.

    This test uses whatever device ``TheDevice`` resolves to locally
    (CPU in CI), but the invariant it asserts -- ``toDevice()`` leaves
    list tensors alone -- is what prevents the crash on CUDA hosts.
    """
    import data as data_mod

    td = data_mod.Data()
    td.train_input = ["a b c", "d e f", "g h i", "j k l"]
    # Per-sentence placeholder tensors, as ``processLM`` creates for
    # masked-prediction mode.
    placeholder = [torch.zeros(1) for _ in td.train_input]
    td.train_output = placeholder
    td.validation_input = []
    td.validation_output = []
    td.test_input = []
    td.test_output = []

    td.toDevice()

    # The list identity / tensor identity should be preserved -- toDevice
    # must not have cloned each element onto some other device.
    assert td.train_output is placeholder, (
        "toDevice unexpectedly rebuilt the list-of-tensor split"
    )
    for t in td.train_output:
        assert t.device.type == "cpu", (
            f"list-of-tensor output element moved off CPU: {t.device}"
        )


def test_data_loader_list_outputs_survive_worker_pickling():
    """End-to-end: a streaming DataLoader with ``num_workers=1`` over a
    list-of-tensor output split must not raise. The worker must be able
    to pickle each slice back to the main process.

    Skipped on platforms where ``fork`` isn't available and spawning is
    too slow to be worth running in the fast suite.
    """
    import multiprocessing as mp
    if mp.get_start_method(allow_none=True) == "spawn":
        pytest.skip("spawn start-method is too slow for a fast unit test")

    import data as data_mod

    td = data_mod.Data()
    td.train_input = [f"sent {i}" for i in range(8)]
    td.train_output = [torch.zeros(1) for _ in td.train_input]
    td.toDevice()  # must leave the list on CPU

    loader = td.data_loader(
        split="train", num_streams=4,
        num_workers=1, prefetch_factor=2,
    )
    batches = list(loader)
    assert len(batches) == 2   # stream_length = 8 // 4
    inp0, out0 = batches[0]
    assert list(inp0) == ["sent 0", "sent 2", "sent 4", "sent 6"]
    assert all(isinstance(t, torch.Tensor) for t in out0)
    assert all(t.device.type == "cpu" for t in out0)
