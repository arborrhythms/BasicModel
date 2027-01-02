"""Dataset loading, FineWeb-EDU streaming, and data utilities.

Data class loads, preprocesses, and serves train/validation/test splits for
MNIST (numeric), XOR (toy text), Rotten Tomatoes (real text), inline XML,
and FineWeb-EDU shards.

FineWeb-EDU streaming downloads and reads parquet shards from HuggingFace,
shared by both embed.py (embedding training) and BasicModel.py (model training).
"""

import copy
import hashlib
import json
import os
import random
import time
from contextlib import contextmanager

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import requests
import torch
import torch.nn.functional as F
from torch.utils.data import IterableDataset, DataLoader
from datasets import load_dataset

import util
from util import ProjectPaths
from What import (DataPresentation, What, WhatAnswer, WhatQuestion,
                  WhatRelation)

TheDevice = util.TheDevice


# ---------------------------------------------------------------------------
# FineWeb-EDU streaming
# ---------------------------------------------------------------------------

BASE_URL = "https://huggingface.co/datasets/karpathy/fineweb-edu-100b-shuffle/resolve/main"
MAX_SHARD = 1822

def _shard_filename(index):
    return f"shard_{index:05d}.parquet"


def _file_fingerprint(path):
    """Return immutable local provenance for one corpus shard."""
    if not os.path.isfile(path):
        # Test/fake iterators may supply a logical shard name without a local
        # payload. Production ``get_shard_paths`` only returns real files.
        return {
            "name": os.path.basename(path),
            "bytes": None,
            "sha256": None,
        }
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return {
        "name": os.path.basename(path),
        "bytes": int(os.path.getsize(path)),
        "sha256": digest.hexdigest(),
    }


def download_shard(index, data_dir):
    """Download a single shard if not already present. Returns filepath or None.

    Retries up to 5 times with exponential backoff. Uses a ``.tmp``
    file rename to avoid leaving a partial parquet on disk on failure.
    Returns ``None`` after all retries fail (logs to stdout).
    """
    filename = _shard_filename(index)
    filepath = os.path.join(data_dir, filename)
    if os.path.exists(filepath):
        return filepath
    url = f"{BASE_URL}/{filename}"
    max_attempts = 5
    for attempt in range(1, max_attempts + 1):
        try:
            response = requests.get(url, stream=True, timeout=30)
            response.raise_for_status()
            temp_path = filepath + ".tmp"
            with open(temp_path, 'wb') as f:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
            os.rename(temp_path, filepath)
            return filepath
        except (requests.RequestException, IOError) as e:
            for path in [filepath + ".tmp", filepath]:
                if os.path.exists(path):
                    try:
                        os.remove(path)
                    except OSError:
                        pass
            if attempt < max_attempts:
                time.sleep(2 ** attempt)
            else:
                print(f"Failed to download {filename} after {max_attempts} attempts: {e}")
                return None
    return None

def get_shard_paths(data_dir, num_shards=1, random_select=False):
    """Ensure shards are downloaded and return their file paths.

    ``random_select`` picks ``num_shards`` distinct indices from the
    valid range for variety across runs; otherwise indices are
    contiguous from 0. Creates ``data_dir`` if missing. Skips any
    index whose download fails.
    """
    os.makedirs(data_dir, exist_ok=True)
    if random_select and num_shards <= MAX_SHARD:
        import random as _rng
        indices = sorted(_rng.sample(range(MAX_SHARD + 1), num_shards))
        print(f"  Random shard indices: {indices}")
    else:
        indices = list(range(min(num_shards, MAX_SHARD + 1)))
    paths = []
    for i in indices:
        path = download_shard(i, data_dir)
        if path:
            paths.append(path)
    return paths

def iter_documents(shard_paths, max_docs=None):
    """Yield text documents from parquet shard files.

    Reads each shard row-group at a time to avoid materializing the
    entire shard in memory. Stops after ``max_docs`` documents when
    set; otherwise yields everything.
    """
    count = 0
    for filepath in shard_paths:
        pf = pq.ParquetFile(filepath)
        for rg_idx in range(pf.num_row_groups):
            rg = pf.read_row_group(rg_idx)
            texts = rg.column('text').to_pylist()
            for text in texts:
                yield text
                count += 1
                if max_docs is not None and count >= max_docs:
                    return


class SentenceStreamDataset(IterableDataset):
    """Yields B-wide batches from B contiguous streams of the dataset.

    The ordered ``inputs`` sequence is split into ``num_streams`` contiguous
    slabs of equal length ``L = len(inputs) // num_streams`` (any tail
    shorter than ``num_streams`` is dropped so every step is rectangular).
    At step ``t`` the dataset yields a batch of ``num_streams`` items, where
    position ``b`` is ``inputs[b * L + t]`` -- so batch row ``b`` sees a
    coherent document-order stream across all steps.

    ``inputs`` may be a list (of strings or per-item tensors) or a pre-
    stacked tensor of shape ``[N, ...]``. ``outputs`` is a parallel
    structure; pass ``None`` for unsupervised / inference paths. When
    supplied, each step yields ``(input_batch, output_batch)``; otherwise
    just ``input_batch``.

    Designed to be wrapped in ``DataLoader(ds, batch_size=None, ...)`` so
    the dataset self-batches and the DataLoader only provides async
    prefetch.

    Two cursor modes share the same ``next_tick`` interface:

    * **Byte cursor** (``slab_bytes`` set): per-row byte cursor that
      walks each document one ``slab_bytes``-byte slab at a time. A
      document longer than one slab is consumed across multiple ticks
      for the same row; documents are concatenated end-to-end within a
      row's stream. ``hard_eos[b]`` marks ticks that complete a
      document (host-side bool, no GPU sync). Used for AR text byte
      training (``runEpoch`` cursor branch).

    * **Trial cursor** (``slab_bytes`` is ``None``): each tick yields
      one batch of ``num_streams`` trials (one per row); the cursor's
      step counter advances by 1. ``hard_eos = [True] * B`` every tick
      because each trial completes immediately. Used for non-AR /
      numeric / non-byte data (MNIST, XOR with labels), per
      the brick-vectorization handoff §8e ("data cursor aligns with
      the trial" for non-AR paths).

    The legacy ``__iter__`` path is preserved for callers that hold a
    ``DataLoader`` directly (existing tests).
    """

    def __init__(self, inputs, num_streams, outputs=None, slab_bytes=None,
                 document_ids=None, fixed_width=False):
        """Split ``inputs`` into ``num_streams`` contiguous slabs.

        ``slab_bytes`` selects byte-cursor mode (UTF-8 walk over text
        rows) when set; ``None`` selects trial-cursor mode (one tick =
        one batch of trials). Tail items past ``num_streams *
        stream_length`` are dropped so every step is rectangular.
        """
        n = (inputs.shape[0] if isinstance(inputs, torch.Tensor)
             else len(inputs))
        if n == 0:
            raise ValueError("SentenceStreamDataset: inputs is empty")
        if num_streams < 1:
            raise ValueError(f"num_streams must be >= 1, got {num_streams}")
        if num_streams > n and not fixed_width:
            raise ValueError(
                f"num_streams={num_streams} exceeds available items={n}"
            )
        self.inputs = inputs
        self.outputs = outputs
        if document_ids is not None and len(document_ids) != n:
            raise ValueError("one document ID is required per source item")
        self.document_ids = None if document_ids is None else tuple(document_ids)
        self.num_streams = num_streams
        self.stream_length = n // num_streams
        self.fixed_width = bool(fixed_width)
        self._windows = None
        if fixed_width:
            # Assign whole conversations contiguously; never split their STM
            # context across lanes. Empty windows are genuine inactive lanes.
            boundaries = [0] + [i for i in range(1, n)
                if document_ids is None or document_ids[i] != document_ids[i-1]] + [n]
            groups = len(boundaries)-1
            self._windows = [(boundaries[b*groups//num_streams],
                              boundaries[(b+1)*groups//num_streams])
                             for b in range(num_streams)]
            self.stream_length = max(hi-lo for lo, hi in self._windows)
        # Cursor state. Two regimes share ``next_tick``:
        #   * Byte cursor (slab_bytes set): per-row (doc_idx, offset)
        #     walks UTF-8 byte streams. Used by AR text byte training.
        #   * Trial cursor (slab_bytes=None): one tick = one batch of
        #     trials. ``_trial_step`` is the timestep cursor; reaches
        #     ``stream_length`` when the epoch is done.
        self.slab_bytes = slab_bytes
        if slab_bytes is not None:
            if slab_bytes < 1:
                raise ValueError(f"slab_bytes must be >= 1, got {slab_bytes}")
            self.doc_idx = [b * self.stream_length for b in range(num_streams)]
            self.offset = [0] * num_streams
            self._encoded_cache = {}  # doc_idx -> bytes, populated lazily
        else:
            self._trial_step = 0
        # Per-row sentence cursor for length/unit-validated complete-sentence
        # streaming. Initialized lazily by ``next_tick(...)`` when sentence
        # validation arguments are supplied, preserving the legacy trial cursor
        # when called without them.
        self._stream_steps = None
        # Exact source rows emitted by the most recent cursor call. This is
        # copied into the prefetch queue beside its tick, so Teacher addressing
        # remains exact even when the producer has already advanced again.
        self.last_source_indices = None

    def __len__(self):
        """Number of timesteps in one epoch (per-stream length)."""
        return self.stream_length

    @staticmethod
    def _slice(data, indices):
        if data is None:
            return None
        if isinstance(data, torch.Tensor):
            return data[indices]
        return [data[i] for i in indices]

    def __iter__(self):
        """Back-compat trial iterator: yield one batch per timestep.

        Iterates the trial-cursor logic sharded across DataLoader
        workers so ``num_workers>0`` doesn't replay the same batches.
        Canonical access is ``next_tick``; ``__iter__`` exists for tests
        that hold a DataLoader directly.
        """
        # Back-compat path for callers that hold the ``DataLoader``
        # directly (existing tests, e.g. test_stream_smoke). The
        # canonical dispatch under the brick-vectorization handoff
        # §8e is ``next_tick`` (cursor universal); the runEpoch outer
        # loop never iterates the DataLoader. ``__iter__`` here mirrors
        # the trial-cursor's per-tick logic, sharded across workers.
        L = self.stream_length
        B = self.num_streams
        # Shard the timestep range across DataLoader workers so num_workers>0
        # doesn't replay the same batches num_workers times. Each worker gets
        # every Nth step starting at its worker_id.
        worker_info = torch.utils.data.get_worker_info()
        if worker_info is None:
            start, stride = 0, 1
        else:
            start, stride = worker_info.id, worker_info.num_workers
        for t in range(start, L, stride):
            if self._windows is not None:
                indices = [lo+t if lo+t < hi else None for lo, hi in self._windows]
                self.last_source_indices = [[i] if i is not None else [] for i in indices]
                inp = [self.inputs[i] if i is not None else '' for i in indices]
                if self.outputs is None:
                    yield inp
                else:
                    yield inp, [self.outputs[i] if i is not None else torch.zeros_like(self.outputs[0])
                                for i in indices]
                continue
            indices = [b * L + t for b in range(B)]
            self.last_source_indices = list(indices)
            inp = self._slice(self.inputs, indices)
            if self.outputs is None:
                yield inp
            else:
                yield inp, self._slice(self.outputs, indices)

    # ------------------------------------------------------------------
    # Rolling-cursor mode
    # ------------------------------------------------------------------

    def _doc_bytes(self, doc_idx):
        """Return UTF-8 bytes for ``self.inputs[doc_idx]``, cached.

        Strings are encoded once and cached so repeated tick reads of the
        same long doc avoid re-encoding. Cache is small in practice
        because each row holds at most one open doc at a time.
        """
        cached = self._encoded_cache.get(doc_idx)
        if cached is not None:
            return cached
        item = self.inputs[doc_idx]
        if isinstance(item, str):
            data = item.encode('utf-8')
        elif isinstance(item, (bytes, bytearray)):
            data = bytes(item)
        elif isinstance(item, torch.Tensor):
            # Treat 1D byte tensors as raw bytes (e.g. pre-tokenized inputs).
            data = bytes(item.to(torch.uint8).tolist())
        else:
            raise TypeError(
                f"SentenceStreamDataset cursor: unsupported input type "
                f"{type(item).__name__}; expected str/bytes/Tensor"
            )
        self._encoded_cache[doc_idx] = data
        return data

    def all_done(self):
        """True iff the cursor has consumed all assigned data.

        Byte-cursor mode: every row has crossed its assigned doc window.
        Sentence-cursor mode: every stream has reached its window end.
        Trial-cursor mode: the trial step has reached the stream length.
        """
        if self.slab_bytes is None:
            if self._stream_steps is not None:
                return all(
                    int(step) >= (self._stream_window(b)[1] - self._stream_window(b)[0])
                    for b, step in enumerate(self._stream_steps)
                )
            return self._trial_step >= self.stream_length
        return all(
            self.doc_idx[b] >= (b + 1) * self.stream_length
            for b in range(self.num_streams)
        )

    def next_tick(self, *, max_words=None, word_counter=None, max_bytes=None,
                  byte_counter=None):
        """Read one tick of input across all rows.

        Returns ``(input, output, hard_eos)`` where:

        * **Byte-cursor mode** (``slab_bytes`` set): ``input`` is a
          ``[num_streams, slab_bytes]`` ``uint8`` CPU tensor (bytes past
          the per-row advance are zero -- existing NULL-pad contract);
          ``output`` is ``None`` (AR is self-supervised on the input
          bytes); ``hard_eos[b]`` is True iff the slab consumed the rest
          of row b's current document. Concatenating the per-row
          populated prefixes across consecutive ticks for a single row
          reproduces the original document bytes exactly.

        * **Sentence-cursor mode** (``slab_bytes`` is ``None`` and at least
          one capacity/counter bound is passed): one complete sentence per
          stream row (``""`` once a stream drains its window), skipping
          whitespace-only records and refusing any single overlong sentence.
          ``hard_eos[b]`` is True at window end or document boundary.

        * **Trial-cursor mode** (``slab_bytes`` is ``None`` and no sentence
          bounds are passed): ``input`` and ``output`` are row b's trial at
          the current step -- one item per row, so a list of length
          ``num_streams`` (or a stacked tensor when the underlying inputs are
          tensors). ``hard_eos`` is True at stream end or document change.
        """
        if self.slab_bytes is not None:
            return self._byte_next_tick()
        if max_words is not None or word_counter is not None or max_bytes is not None:
            return self._sentence_next_tick(
                max_words=max_words, word_counter=word_counter,
                max_bytes=max_bytes, byte_counter=byte_counter,
            )
        return self._trial_next_tick()

    def _stream_window(self, stream):
        if self._windows is not None:
            return self._windows[stream]
        return stream * self.stream_length, (stream + 1) * self.stream_length

    def cursor_state(self):
        """Snapshot completed source offsets for a plain sentence stream.

        Trial and byte cursors retain their tick-based checkpoint protocol.
        A continuous brick must be rewound to its completed counts first.
        """
        if self._stream_steps is None:
            return None
        return dict(kind='sentence', version=1, streams=self.num_streams,
                    sentences=len(self.inputs), steps=list(self._stream_steps))

    def restore_cursor(self, state):
        if (self.slab_bytes is not None or state.get('kind') != 'sentence'
                or state.get('version') != 1 or state.get('streams') != self.num_streams
                or state.get('sentences') != len(self.inputs)):
            raise ValueError('sentence resume source or stream layout differs')
        steps = state.get('steps')
        if (not isinstance(steps, list) or len(steps) != self.num_streams
                or any(type(step) is not int or not 0 <= step <= self.stream_length
                       for step in steps)):
            raise ValueError('invalid sentence resume positions')
        self._stream_steps = list(steps)
        self.last_source_indices = None

    def _brick_boundary(self):
        return False

    def _maybe_advance_stage(self):
        return False

    def sentence_brick(self, count, **bounds):
        """Collect up to ``count`` chronological ``B``-lane ticks for one brick."""
        if not (1 <= int(count) <= 16):
            raise ValueError("sentencesPerBrick must be between 1 and 16")
        ticks = []
        for slot in range(count):
            # Do not admit the next curriculum stage in a partial brick.
            if self.all_done() or (slot and self._brick_boundary()):
                break
            items, output, hard = self.next_tick(**bounds)
            sources = copy.deepcopy(getattr(self, "last_source_indices", None))
            ticks.append((items, output, hard, sources))
        return ticks

    def sentence_stream_brick(self, count, *, max_words=None, word_counter=None,
                              max_bytes=None, byte_counter=None, separator=" ",
                              attention_budget=None, refill_limits=None, rounds_per_unit=4):
        """Pack up to ``count`` complete sentences per lane within capacity bounds."""
        from StreamBrick import StreamBrickBatch

        count = int(count)
        if not (1 <= count <= 16):
            raise ValueError("sentencesPerBrick must be between 1 and 16")
        if self.slab_bytes is not None:
            raise RuntimeError("complete-sentence streaming is only valid in trial mode")
        if max_words is not None:
            max_words = int(max_words)
            if max_words < 1:
                raise ValueError(f"sentence capacity must be positive, got {max_words}")
        if refill_limits is not None and (attention_budget is None or
                len(refill_limits) != self.num_streams or any(not 0 <= q <= count for q in refill_limits)):
            raise ValueError("refill requires a valid vacancy bound for every lane")
        if attention_budget is not None and (not word_counter or attention_budget < 1):
            raise ValueError("sentence scheduling requires a word counter and positive attention budget")
        if word_counter is not None and not callable(word_counter):
            raise TypeError("word_counter must be callable")
        if max_bytes is not None:
            max_bytes = int(max_bytes)
            if max_bytes < 1:
                raise ValueError(f"sentence byte capacity must be positive, got {max_bytes}")
            if byte_counter is None:
                byte_counter = lambda value: len(str(value).encode("ascii", errors="replace"))
            elif not callable(byte_counter):
                raise TypeError("byte_counter must be callable")

        while not self.all_done():
            self._maybe_advance_stage()
            if self._stream_steps is None:
                self._stream_steps = [0] * self.num_streams
            start_steps = list(self._stream_steps)
            start_stage = getattr(self, "_stage_index", None)
            lane_texts = [[] for _ in range(self.num_streams)]
            lane_sources = [[] for _ in range(self.num_streams)]
            lane_hard_eos = [[] for _ in range(self.num_streams)]
            steps_after = [[] for _ in range(self.num_streams)]
            stops_brick = [False] * self.num_streams
            joined_texts = []

            for b in range(self.num_streams):
                start, end = self._stream_window(b)
                L = end - start
                cursor = int(self._stream_steps[b])
                joined = ""
                hit_cap = False
                scheduled = page_words = 0
                limit = count if refill_limits is None else refill_limits[b]
                if getattr(self, 'has_scenes', False):
                    # A native scene is one atomic sensory opening. Keep the
                    # configured physical queue, with later slots inactive.
                    limit = min(limit, 1)
                while cursor < L and len(lane_texts[b]) < limit:
                    source_index = start + cursor
                    item = (self.inputs[source_index]
                            if not isinstance(self.inputs, torch.Tensor)
                            else self.inputs[source_index])
                    if word_counter is not None:
                        item_words = int(word_counter(item))
                        if item_words < 1 and not (getattr(self, 'scenes', None) is not None and self.scenes[source_index] is not None):
                            cursor += 1
                            continue
                        if max_words is not None and item_words > max_words:
                            raise ValueError(
                                "complete sentence exceeds the word capacity: "
                                f"source index {source_index} has {item_words} words, "
                                f"capacity is {max_words}; refusing to clip it")
                    elif not str(item).strip():
                        cursor += 1
                        continue
                    if max_bytes is not None:
                        item_bytes = int(byte_counter(item))
                        if item_bytes > max_bytes:
                            raise ValueError(
                                "complete sentence exceeds the byte capacity: "
                                f"source index {source_index} has {item_bytes} bytes, "
                                f"capacity is {max_bytes}; refusing to clip it")
                    if attention_budget is not None and refill_limits is None:
                        from StreamBrick import refill_deadline
                        deadline = refill_deadline(count, attention_budget)
                        cost = min(attention_budget, rounds_per_unit * item_words + 8)
                        # Admit only full sentences. Reserve an eighth of
                        # one sentence budget for the draining lane. A
                        # first sentence is always admitted in its entirety.
                        if scheduled and (scheduled >= deadline or
                                          scheduled + cost > deadline + attention_budget // 8):
                            break
                        if max_words is not None and page_words + item_words > max_words:
                            break
                        page_words += item_words
                    candidate = (None if attention_budget is not None else
                                 str(item) if not lane_texts[b] else f"{joined}{separator}{item}")
                    if lane_texts[b] and attention_budget is None:
                        if max_words is not None and word_counter is not None:
                            cand_words = int(word_counter(candidate))
                            if cand_words > max_words:
                                hit_cap = True
                                break
                        if max_bytes is not None:
                            cand_bytes = int(byte_counter(candidate))
                            if cand_bytes > max_bytes:
                                hit_cap = True
                                break
                    joined = candidate
                    if attention_budget is not None and refill_limits is None:
                        scheduled += cost
                    lane_texts[b].append(str(item))
                    lane_sources[b].append(source_index)
                    cursor += 1
                    while cursor < L:
                        nxt = (self.inputs[start + cursor]
                               if not isinstance(self.inputs, torch.Tensor)
                               else self.inputs[start + cursor])
                        nxt_nonempty = (int(word_counter(nxt)) >= 1 if word_counter is not None else bool(str(nxt).strip()))
                        nxt_nonempty |= getattr(self, 'scenes', None) is not None and self.scenes[start + cursor] is not None
                        if nxt_nonempty:
                            break
                        cursor += 1
                    steps_after[b].append(cursor)
                    lane_hard_eos[b].append(
                        cursor >= L
                        or self.document_ids is None
                        or self.document_ids[source_index] != self.document_ids[start + cursor]
                    )
                    # The public answer belongs to the last presented turn.
                    # Keep preceding context in the ring, but never pack two
                    # independently labelled answers into one output lane.
                    if getattr(self, 'targets', None) is not None and self.targets[source_index] is not None:
                        break
                self._stream_steps[b] = cursor
                if attention_budget is None:
                    joined_texts.append(joined)
                stops_brick[b] = bool(lane_texts[b]) and (len(lane_texts[b]) >= count or hit_cap)

            if any(lane_texts):
                self.last_source_indices = [list(s) for s in lane_sources]
                return StreamBrickBatch(
                    joined_texts=joined_texts,
                    lane_texts=lane_texts,
                    lane_sources=lane_sources,
                    lane_hard_eos=lane_hard_eos,
                    steps_after=steps_after,
                    start_steps=start_steps,
                    start_stage=start_stage,
                    stops_brick=stops_brick,
                    target=count,
                    separator=separator,
                    fixed_width=self.fixed_width,
                )
            if not self._maybe_advance_stage():
                break
        return None

    def rewind_stream_brick(self, brick, completed_counts):
        """Advance each lane's cursor by only the sentences it actually completed."""
        if brick.start_stage is not None and hasattr(self, "_stage_index"):
            self._stage_index = int(brick.start_stage)
        if self._stream_steps is None:
            self._stream_steps = [0] * self.num_streams
        for b in range(self.num_streams):
            done_n = max(0, min(int(completed_counts[b]), len(brick.steps_after[b])))
            if done_n == 0:
                self._stream_steps[b] = int(brick.start_steps[b])
            else:
                self._stream_steps[b] = int(brick.steps_after[b][done_n - 1])
        self._maybe_advance_stage()

    def _sentence_next_tick(
            self, *, max_words=None, word_counter=None, max_bytes=None,
            byte_counter=None):
        """Emit one chronological complete sentence per stream row."""
        if self.slab_bytes is not None:
            raise RuntimeError(
                "complete-sentence streaming is only valid in trial mode")
        if max_words is not None:
            max_words = int(max_words)
            if max_words < 1:
                raise ValueError(
                    f"sentence capacity must be positive, got {max_words}")
        if word_counter is not None and not callable(word_counter):
            raise TypeError("word_counter must be callable")
        if max_bytes is not None:
            max_bytes = int(max_bytes)
            if max_bytes < 1:
                raise ValueError(
                    f"sentence byte capacity must be positive, got {max_bytes}")
            if byte_counter is None:
                byte_counter = lambda value: len(str(value).encode("ascii",
                                                                    errors="replace"))
            if not callable(byte_counter):
                raise TypeError("byte_counter must be callable")
        if self._stream_steps is None:
            self._stream_steps = [0] * self.num_streams

        rows = []
        source_rows = []
        output_rows = [] if self.outputs is not None else None
        hard_eos = []
        for b in range(self.num_streams):
            start, end = self._stream_window(b)
            L = end - start
            cursor = int(self._stream_steps[b])
            selected_item = ""
            selected_source = None
            selected_output = None
            while cursor < L:
                source_index = start + cursor
                item = (self.inputs[source_index]
                        if not isinstance(self.inputs, torch.Tensor)
                        else self.inputs[source_index])
                if word_counter is not None:
                    count = int(word_counter(item))
                    if count < 1 and not (getattr(self, 'scenes', None) is not None and self.scenes[source_index] is not None):
                        cursor += 1
                        continue
                    if max_words is not None and count > max_words:
                        raise ValueError(
                            "complete sentence exceeds the word capacity: "
                            f"source index {source_index} has {count} words, "
                            f"capacity is {max_words}; refusing to clip it")
                if max_bytes is not None:
                    byte_count = int(byte_counter(item))
                    if byte_count > max_bytes:
                        raise ValueError(
                            "complete sentence exceeds the byte capacity: "
                            f"source index {source_index} has {byte_count} bytes, "
                            f"capacity is {max_bytes}; refusing to clip it")
                selected_item = item
                selected_source = source_index
                if output_rows is not None:
                    selected_output = (
                        self.outputs[source_index]
                        if not isinstance(self.outputs, torch.Tensor)
                        else self.outputs[source_index])
                cursor += 1
                while cursor < L and word_counter is not None:
                    nxt = (self.inputs[start + cursor]
                           if not isinstance(self.inputs, torch.Tensor)
                           else self.inputs[start + cursor])
                    if int(word_counter(nxt)) >= 1 or (getattr(self, 'scenes', None) is not None and self.scenes[start + cursor] is not None):
                        break
                    cursor += 1
                break
            self._stream_steps[b] = cursor
            rows.append(selected_item)
            source_rows.append([] if selected_source is None else [selected_source])
            if output_rows is not None:
                output_rows.append(selected_output if selected_output is not None else torch.zeros_like(self.outputs[0]))
            hard_eos.append(
                selected_source is None
                or cursor >= L
                or self.document_ids is None
                or self.document_ids[selected_source] != self.document_ids[start + cursor]
            )
        self.last_source_indices = source_rows
        return rows, output_rows, hard_eos

    def _byte_next_tick(self):
        """Read one byte-cursor tick of ``slab_bytes`` bytes per row.

        Returns ``(slab[B, slab_bytes] uint8, None, hard_eos[B])``.
        Rows that finished their assigned window emit pure NULL pads.
        Rows that crossed a doc boundary set hard_eos True and advance
        to the next doc; mutates per-row ``doc_idx`` / ``offset`` state.
        """
        slab = torch.zeros(
            self.num_streams, self.slab_bytes, dtype=torch.uint8)
        hard_eos = [False] * self.num_streams
        source_rows = []
        for b in range(self.num_streams):
            window_end = (b + 1) * self.stream_length
            if self.doc_idx[b] >= window_end:
                # Row exhausted its assigned window; emit pure NULLs.
                source_rows.append([])
                continue
            source_rows.append([int(self.doc_idx[b])])
            doc = self._doc_bytes(self.doc_idx[b])
            remaining = len(doc) - self.offset[b]
            advance = min(self.slab_bytes, remaining)
            if advance > 0:
                # Copy the slab range into a writable bytearray so
                # frombuffer doesn't pin the immutable bytes object.
                buf = bytearray(doc[self.offset[b]:self.offset[b] + advance])
                slab[b, :advance] = torch.frombuffer(buf, dtype=torch.uint8)
            self.offset[b] += advance
            if self.offset[b] >= len(doc):
                hard_eos[b] = True
                # Drop the cached encoded bytes for the doc we just finished.
                self._encoded_cache.pop(self.doc_idx[b], None)
                self.doc_idx[b] += 1
                self.offset[b] = 0
        # Byte mode: AR is self-supervised, no separate output.
        self.last_source_indices = source_rows
        return slab, None, hard_eos

    def _trial_next_tick(self):
        """Read one trial-cursor tick (one trial per row).

        Returns ``(input, output, hard_eos)``. Addressed sentence trials
        reset hard only when the row ends or its document changes; independent
        trials and past-end ticks use all-True hard_eos for a clean boundary.
        Advances ``self._trial_step``.
        """
        if self._windows is not None:
            return self._sentence_next_tick()
        if self._trial_step >= self.stream_length:
            # Defensive: callers should check all_done() first; emit an
            # empty batch with all-True hard_eos so the outer loop's
            # post-tick housekeeping cleans up cleanly.
            empty_inp = self._slice(self.inputs, [])
            empty_out = (self._slice(self.outputs, [])
                         if self.outputs is not None else None)
            self.last_source_indices = [[] for _ in range(self.num_streams)]
            return empty_inp, empty_out, [True] * self.num_streams
        L = self.stream_length
        indices = [b * L + self._trial_step for b in range(self.num_streams)]
        inp = self._slice(self.inputs, indices)
        out = (self._slice(self.outputs, indices)
               if self.outputs is not None else None)
        self.last_source_indices = list(indices)
        self._trial_step += 1
        # A split sentence is an atomic input, but several inputs can belong
        # to the same document. The model's sentence reset still runs each
        # tick; hard reset follows corpus identity (or the legacy independent
        # trial contract when no document metadata was supplied).
        hard_eos = [
            self.document_ids is None or self._trial_step >= L
            or self.document_ids[index] != self.document_ids[index + 1]
            for index in indices]
        return inp, out, hard_eos

    def reset_cursor(self):
        """Rewind the cursor for a fresh epoch.

        Byte-cursor mode: every row's (doc_idx, offset) returns to the
        start of its assigned window; the byte cache clears.

        Trial-cursor mode: the step counter returns to 0.
        """
        if self.slab_bytes is None:
            self._trial_step = 0
            self._stream_steps = None
            self.last_source_indices = None
            return
        self.doc_idx = [
            b * self.stream_length for b in range(self.num_streams)]
        self.offset = [0] * self.num_streams
        self._encoded_cache.clear()
        self.last_source_indices = None

    def progress(self):
        """Return cursor progress as a fraction in ``[0.0, 1.0]``.

        Byte-cursor mode: average doc-fraction across all streams.
        Each stream owns ``stream_length`` docs starting at its window
        offset; ``doc_idx[b] - b * stream_length`` is the count of
        docs row b has fully consumed. We add a fractional contribution
        from any in-progress doc using ``offset[b] / len(doc)`` so the
        report ticks smoothly within a long doc rather than jumping at
        each doc boundary.

        Trial-cursor mode: ``_trial_step / stream_length`` (each tick
        is one trial per row).

        ``runEpoch`` calls this once per tick to display
        ``batch = N (..., X.X%)``. Cheap: the in-progress doc's bytes
        are already cached by the cursor's last read.
        """
        if self.slab_bytes is None:
            L = self.stream_length
            if L <= 0:
                return 1.0
            if self._stream_steps is not None:
                return min(1.0, max(
                    0.0,
                    sum(self._stream_steps)
                    / float(self.num_streams * L)))
            return min(1.0, max(0.0, self._trial_step / L))
        total_docs = self.num_streams * self.stream_length
        if total_docs <= 0:
            return 1.0
        consumed = 0.0
        for b in range(self.num_streams):
            row_start = b * self.stream_length
            consumed += (self.doc_idx[b] - row_start)
            # Fractional credit for the in-progress doc
            window_end = (b + 1) * self.stream_length
            if self.doc_idx[b] < window_end and self.offset[b] > 0:
                cur_doc = self._encoded_cache.get(self.doc_idx[b])
                if cur_doc is not None and len(cur_doc) > 0:
                    consumed += min(1.0, self.offset[b] / len(cur_doc))
        return min(1.0, max(0.0, consumed / total_docs))


# ---------------------------------------------------------------------------
# Data class
# ---------------------------------------------------------------------------

class Data():
    """Dataset container: loads, preprocesses, and serves train/validation/test splits.

    Supports MNIST (numeric), XOR (toy text), and Rotten Tomatoes (real text).
    Text datasets go through ``processLM()`` which tokenizes via ``stringTensor()``
    (ASCII byte encoding, zero-padded to ``inputLength``) and builds an immutable
    source buffer for span-table integration.

    After ``load()``, tensors are moved to ``TheDevice`` and pre-shaped to
    [N, D, 1] so the training loop avoids per-batch unsqueezes.

    A single global instance ``TheData`` is used by ``BasicModelFactory.run()``.
    """
    train_input       = []
    train_output      = []
    validation_input  = []
    validation_output = []
    test_input        = []
    test_output       = []

    inputLength       = 4096   # max byte length for text inputs (zero-padded)
    combinedTokens    = []

    def __init__(self):
        """Initialize empty train / validation / test splits.

        Populates per-split input / output lists, the combined-tokens
        vocabulary slot, reconstruction buffers, and the global min/max
        scaling values (filled later by ``_compute_ranges``).
        """
        self.train_input       = []
        self.train_output      = []
        self.validation_input  = []
        self.validation_output = []
        self.test_input        = []
        self.test_output       = []
        self.combinedTokens    = []
        self.reconstructed_input  = None  # filled after reverse pass (buffer strings)
        self.reconstructed_output = None  # filled after output reverse
        # Global min/max for data scaling (computed by _compute_ranges)
        self.input_min  = None
        self.input_max  = None
        self.output_min = None
        self.output_max = None
        # True  => measured presence features -> [0,1] percept hypercube.
        # False => signed embedding vectors (text) -> keep [-1,1].
        # Set per-dataset by _compute_ranges (doc/Spaces.md#percept-live-path).
        self.input_presence = True
        # Self-supervised corpora still carry placeholder OutputSpace tensors
        # for batching, but those placeholders are not supervised targets.
        self.has_supervised_outputs = False
        # Optional text answers remain loss-side labels; the loader tensors
        # are only batching sentinels, never a numeric answer vocabulary.
        self.text_answers = None
        self.grammar_lessons = {"train": [], "validation": [], "test": []}
        self.source_manifest = None
        # Parallel objective addresses for the Teacher's direct
        # What(where, when) lookup. FineWeb fills document/sentence/span
        # coordinates; other datasets receive deterministic row addresses.
        self.source_addresses = {
            "train": [], "validation": [], "test": []
        }
        # Model-produced presentation outputs are kept apart from supplied
        # labels.  This preserves stable presentation indices without ever
        # turning an inference response into a supervised target.
        self._generated_outputs = {
            "train": {}, "validation": {}, "test": {}, "runtime": {}
        }
        # Teacher-owned discourse scope. This is request-scoped metadata,
        # never a clean reconstruction target and never checkpoint state.
        self.active_context = None
        # ``_runtime_mode`` retired 2026-05-14 alongside ARIR; runtime
        # callers no longer pass a mode token.  Field kept on the class
        # at None so legacy ``getattr(data, '_runtime_mode', None)``
        # reads stay well-defined; remove next release.
        self._runtime_mode = None

    @property
    def nInput(self):
        """Number of input features, derived from train_input shape.

        Tensor inputs: dim 1; list inputs (LM): list length.
        """
        if isinstance(self.train_input, torch.Tensor):
            return self.train_input.shape[1]
        return len(self.train_input)  # list of strings for LM

    @property
    def inputDim(self):
        """Dimensionality per input feature, derived from train_input shape.

        Returns ``train_input.shape[2]`` for 3D tensor data, else 1.
        """
        if isinstance(self.train_input, torch.Tensor) and self.train_input.ndim >= 3:
            return self.train_input.shape[2]
        return 1

    @property
    def nOutput(self):
        """Number of output features, derived from train_output shape.

        Tensor outputs: dim 1; list-of-tensor outputs: length of the
        first item; empty list: 0.
        """
        if isinstance(self.train_output, torch.Tensor):
            return self.train_output.shape[1]
        if isinstance(self.train_output, list) and len(self.train_output) > 0:
            return len(self.train_output[0])
        return 0

    @property
    def outputDim(self):
        """Dimensionality per output feature, derived from train_output shape.

        Returns ``train_output.shape[2]`` for 3D tensor data, else 1.
        """
        if isinstance(self.train_output, torch.Tensor) and self.train_output.ndim >= 3:
            return self.train_output.shape[2]
        return 1

    def load(self, dataset, num_shards=1, max_docs=10000, shard_dir=None,
             dat=None, random_shards=False, max_tokens=None,
             max_sentence_words=None):
        """Dispatch to the per-dataset loader, then compute ranges + move to device.

        ``dataset`` selects ``mnist`` / ``xor`` / ``text``
        (FineWeb-EDU shards) / ``inline`` (XML payload). Mutates the
        train / validation / test attributes and the min/max scaling
        values; finally moves tensors to ``TheDevice``.
        """
        self.has_supervised_outputs = False
        self.text_answers = None
        self.source_manifest = {"dataset": str(dataset)}
        self.grammar_lessons = {"train": [], "validation": [], "test": []}
        self.source_addresses = {
            "train": [], "validation": [], "test": []
        }
        self._generated_outputs = {
            "train": {}, "validation": {}, "test": {}, "runtime": {}
        }
        if dataset == "mnist":
            self.loadMNist()
        if dataset == "images":
            from image_corpus import load
            name = (dat or {}).get('imageCorpus', 'shapes')
            for split in ('train', 'validation', 'test'):
                pixels, labels = load(name, split)
                setattr(self, split + '_input', pixels)
                setattr(self, split + '_output', torch.nn.functional.one_hot(labels, 10).float())
            self.has_supervised_outputs = True
            self.inputLength = int(pixels.shape[-2] * pixels.shape[-1])
        if dataset == "xor":
            self.loadXOR()
        if dataset == "phrases":
            self.loadPhrases()
        if dataset == "grammar":
            self.loadGrammarLessons()
        if dataset == "substitution":
            self.loadSubstitution()
        if dataset == "queries":
            self.loadQueries()
        if dataset == "sequences":
            self.loadSequences()
        if dataset == "text":
            self.loadShards(num_shards, max_docs, shard_dir,
                            random_shards=random_shards,
                            max_tokens=max_tokens,
                            max_sentence_words=max_sentence_words)
        if dataset == "curriculum":
            if max_tokens is not None:
                raise ValueError('curriculum inputs are complete sentences; max_tokens would clip them')
            from Corpus import load_curriculum
            load_curriculum(self, dat or {}, max_docs=max_docs,
                            max_sentence_words=max_sentence_words)
        if dataset == "xml":
            self.loadXML((dat or {}).get("path"))
        if dataset == "inline":
            self.loadInline(dat or {})
        if dataset == "math":
            self.loadMath(dat or {})
        if dataset == "felt":
            self.loadFelt()
        if dataset == "math_chain":
            self.loadMathChain(dat or {})
        if dataset == "mnist":
            self.has_supervised_outputs = True
        self._compute_ranges()
        self.toDevice()
    def toDevice(self):
        """Move pre-stacked data tensors to TheDevice and pre-shape them.

        Applies the trailing-dim unsqueeze that ``prepInput`` / ``prepOutput``
        used to apply per-batch so the hot loop avoids both the unsqueeze
        and a redundant ``.to()`` call.

        List-of-tensor splits (e.g. masked-LM placeholder outputs, per-
        sentence targets) are deliberately left on CPU: the streaming
        ``DataLoader`` pickles slices of these lists across worker
        processes, and live CUDA tensors can't cross that boundary.
        ``prepInput`` / ``prepOutput`` still call ``.to(TheDevice.get())``
        after stacking in the main process, so the per-batch transfer
        cost stays O(batch) rather than O(dataset).
        """
        for attr in ("train_input", "train_output",
                      "test_input", "test_output",
                      "validation_input", "validation_output"):
            v = getattr(self, attr)
            if isinstance(v, torch.Tensor):
                v = v.to(TheDevice.get())
                if v.ndim == 2:          # [N, D] -> [N, D, 1]
                    v = v.unsqueeze(2)
                setattr(self, attr, v)
            elif isinstance(v, list):
                # List-of-tensors must live on CPU: the streaming
                # DataLoader pickles slices of these lists across worker
                # processes, and live accelerator tensors (CUDA / MPS)
                # cannot be reduced for cross-process sharing. The
                # default torch device may be an accelerator in this
                # environment, so tensors created via plain
                # ``torch.zeros(...)`` in ``processLM`` may already be
                # off-CPU -- move them back here, in place, to preserve
                # list identity for any external references.
                for i, t in enumerate(v):
                    if isinstance(t, torch.Tensor) and t.device.type != "cpu":
                        v[i] = t.cpu()

    def _compute_ranges(self):
        """Compute global scalar min/max for input and output data.

        Called at the end of each load*() method, before toDevice().
        These values are used by InputSpace (scale to [0,1]) and
        OutputSpace (rescale from [-1,1] to original range).
        """
        if isinstance(self.train_input, torch.Tensor):
            self.input_min = self.train_input.min().item()
            self.input_max = self.train_input.max().item()
            self.input_presence = True   # measured features -> [0,1] presence
        else:
            # Text data: embedded, L2-normalized -> elements in [-1, 1]. These
            # are SIGNED embedding vectors (concept-ish), not one-sided
            # presence, so they keep the signed [-1,1] canonical range until
            # the percept lexicon itself moves to [0,1]
            # (doc/Spaces.md#percept-live-path -- the half-done move breaks the
            # invertible embedding reconstruction chain, e.g. XOR_exact).
            self.input_min = -1.0
            self.input_max = 1.0
            self.input_presence = False
        if isinstance(self.train_output, torch.Tensor):
            self.output_min = self.train_output.min().item()
            self.output_max = self.train_output.max().item()
        elif isinstance(self.train_output, list) and len(self.train_output) > 0:
            if isinstance(self.train_output[0], torch.Tensor):
                stacked = torch.stack(self.train_output)
                self.output_min = stacked.min().item()
                self.output_max = stacked.max().item()

    def normalize(self, x, which="input"):
        """Normalize x into the canonical range for the given role.

        Args:
            x: tensor to normalize.
            which: "input" scales [input_min, input_max] -> [0, 1] when
                   ``input_presence`` (measured presence on the positive unit
                   hypercube: 0 = absent / nothing, 1 = present / everything;
                   one-sided, the percept antipode is the complement 1-x -- see
                   doc/Spaces.md#percept-live-path). Restores the [0,1] target the
                   _compute_ranges docstring always declared. Signed text
                   embeddings (``input_presence`` False) keep the [-1,1] map
                   (the prior ``* 2 - 1``) until the lexicon moves to [0,1].
                   "output" scales [output_min, output_max] -> [-1, 1].
        """
        if which == "input":
            if self.input_min is None or self.input_max is None or self.input_max == self.input_min:
                return x
            u = (x - self.input_min) / (self.input_max - self.input_min)   # -> [0,1]
            return u if getattr(self, "input_presence", True) else u * 2 - 1
        else:
            if self.output_min is None or self.output_max is None or self.output_max == self.output_min:
                return x
            return (x - self.output_min) / (self.output_max - self.output_min) * 2 - 1

    def denormalize(self, x, which="input"):
        """Reverse normalize(): map from canonical range back to data range.

        Args:
            x: tensor to denormalize.
            which: "input" inverts the input normalize above -- [0,1] ->
                   [input_min, input_max] for presence data, [-1,1] -> range
                   for signed embeddings.
                   "output" scales [-1, 1] -> [output_min, output_max].
        """
        if which == "input":
            if self.input_min is None or self.input_max is None or self.input_max == self.input_min:
                return x
            u = x if getattr(self, "input_presence", True) else (x + 1) / 2
            return u * (self.input_max - self.input_min) + self.input_min
        else:
            if self.output_min is None or self.output_max is None or self.output_max == self.output_min:
                return x
            return (x + 1) / 2 * (self.output_max - self.output_min) + self.output_min

    def set_context_whole(self, context):
        """Install the corpus/book/conversation whole for subsequent reads."""
        self.active_context = context
        return context

    def source_address(self, split, row):
        """Return the lossless objective address for one source row."""
        split = str(split)
        row = int(row)
        addresses = self.source_addresses.get(split)
        if addresses is None:
            raise KeyError(f"unknown data split {split!r}")
        if row < 0 or row >= len(addresses):
            raise IndexError(
                f"source row {row} is outside {split} address length "
                f"{len(addresses)}"
            )
        return dict(addresses[row])

    def _what_split_values(self, split, role="input"):
        """Return one logical split side without manufacturing a target."""
        split = str(split)
        if split == "runtime":
            # ``runtime_batch`` stages its transient values into the training
            # fields, but its questions retain their honest runtime split.
            attr = f"train_{role}"
        else:
            attr = f"{split}_{role}"
        if not hasattr(self, attr):
            raise KeyError(f"unknown data split {split!r}")
        return getattr(self, attr)

    @staticmethod
    def _what_value_at(values, row, *, split, role):
        row = int(row)
        if values is None or row < 0 or row >= len(values):
            length = 0 if values is None else len(values)
            raise IndexError(
                f"presentation {row} is outside {split} {role} length {length}")
        return values[row]

    def what_extent(self, split):
        """Number of presentations in ``split``: the period of the absolute
        ``.where`` ladder the model uses to encode a question's position."""
        values = self._what_split_values(split, "input")
        return 0 if values is None else len(values)

    def _same_what_document(self, question, target_where):
        """Whether a relative lookup stays inside one addressed document."""
        addresses = self.source_addresses.get(question.split)
        if addresses is None:
            return False
        if (question.where < 0 or target_where < 0
                or question.where >= len(addresses)
                or target_where >= len(addresses)):
            return False
        origin = addresses[question.where]
        target = addresses[target_where]
        return (str(origin.get("split", question.split))
                == str(target.get("split", question.split))
                == question.split
                and origin.get("document") == target.get("document"))

    def what(self, question):
        """Resolve the dataset's desired answer to a model-visible question.

        Present answers come from the current input, temporal answers from a
        document-safe relative input row, and supervised answers from the
        supplied output side.  Inference has no dataset answer.  Unavailable
        temporal coordinates are ordinary results rather than exceptions.
        """
        if not isinstance(question, WhatQuestion):
            raise TypeError("Data.what expects a WhatQuestion")

        relation = question.relation
        if relation is WhatRelation.INFERENCE:
            return WhatAnswer.unavailable(
                question, "inference presentations have no supplied answer")

        try:
            if relation is WhatRelation.SUPERVISED:
                if not bool(self.has_supervised_outputs):
                    return WhatAnswer.unavailable(
                        question, "the split has no supplied supervised output")
                values = (self.text_answers.get(question.split, ())
                          if self.text_answers is not None else
                          self._what_split_values(question.split, "output"))
                value = self._what_value_at(
                    values, question.where, split=question.split, role="output")
                if (value is None or isinstance(value, (str, bytes, list, tuple)) and len(value) == 0
                        or torch.is_tensor(value) and value.numel() == 0):
                    return WhatAnswer.silence(question)
                return WhatAnswer(
                    question=question, what=value, provenance="data",
                    source_where=question.where)

            values = self._what_split_values(question.split, "input")
            target_where = question.target_where
            # Validate the presented row too; a relative target cannot make
            # an invalid anchor presentation valid.
            self._what_value_at(
                values, question.where, split=question.split, role="input")
            if relation in (WhatRelation.PAST, WhatRelation.FUTURE):
                if not self._same_what_document(question, target_where):
                    return WhatAnswer.unavailable(
                        question,
                        "relative temporal target crosses a split/document boundary")
            value = self._what_value_at(
                values, target_where, split=question.split, role="input")
            return WhatAnswer(
                question=question, what=value, provenance="data",
                source_where=target_where)
        except (KeyError, IndexError) as exc:
            return WhatAnswer.unavailable(question, str(exc))

    def presentation(self, question, *, include_desired=True):
        """Return the stable input/output reservation for ``question.where``."""
        if not isinstance(question, WhatQuestion):
            raise TypeError("Data.presentation expects a WhatQuestion")
        values = self._what_split_values(question.split, "input")
        source = self._what_value_at(
            values, question.where, split=question.split, role="input")
        presented_input = question.prompt if question.prompt is not None else source
        generated = self._generated_outputs.get(question.split, {}).get(
            question.where)
        if generated is not None:
            output = generated
        elif include_desired:
            desired = self.what(question)
            output = desired if desired.available else None
        else:
            output = None
        return DataPresentation(
            question=question, input=presented_input, output=output)

    def attach_output(self, question, answer):
        """Attach one model response without changing indices or labels."""
        if not isinstance(question, WhatQuestion):
            raise TypeError("Data.attach_output expects a WhatQuestion")
        if not isinstance(answer, WhatAnswer):
            raise TypeError("Data.attach_output expects a WhatAnswer")
        if not answer.available:
            raise ValueError("cannot attach an unavailable model response")
        if answer.provenance != "model":
            raise ValueError("only model-provenance responses may be attached")
        if (answer.question.split != question.split
                or answer.question.where != question.where):
            raise ValueError("answer belongs to a different presentation")
        # Bounds-check the reserved presentation before writing its output.
        values = self._what_split_values(question.split, "input")
        self._what_value_at(
            values, question.where, split=question.split, role="input")
        outputs = self._generated_outputs.setdefault(question.split, {})
        outputs[question.where] = answer
        return self.presentation(question, include_desired=False)

    @contextmanager
    def runtime_batch(self, inputs, outputs=None, mode=None, context=None, document_keys=None):
        """Stage transient inference data into ``train_input`` / ``train_output``.

        Saves and restores the previous contents so training data is not
        corrupted (training and inference never overlap in practice).
        ``context`` optionally scopes the transient input to an explicit
        corpus/book/conversation whole and is restored on exit. ``mode`` is
        accepted for back-compat and ignored; the legacy ARIR-mode signalling
        retired 2026-05-14.
        """
        del mode  # retained for signature back-compat only
        saved_input = self.train_input
        saved_output = self.train_output
        saved_context = self.active_context
        had_runtime_addresses = "runtime" in self.source_addresses
        saved_runtime_addresses = self.source_addresses.get("runtime")
        saved_runtime_outputs = self._generated_outputs.get("runtime", {})
        self.train_input = inputs
        self.train_output = outputs
        values = (
            list(inputs)
            if not isinstance(inputs, torch.Tensor)
            else [inputs[row] for row in range(int(inputs.shape[0]))]
        )
        if document_keys is None:
            import hashlib
            conversation = getattr(context, 'identity', str(context) if context is not None else 'direct')
            document_keys = [('conversation', conversation, hashlib.sha256(
                (value.encode() if isinstance(value, str) else value.detach().cpu().numpy().tobytes())
            ).hexdigest()) for value in values]
        if len(document_keys) != len(values):
            raise ValueError('one document key is required per runtime source')
        self.source_addresses["runtime"] = [
            {
                "split": "runtime",
                "document_key": document_keys[row],
                "row": row,
                "document": row,
                "sentence": 0,
                "char_start": 0,
                "char_end": len(value) if isinstance(value, str) else 0,
                "external_id": None,
                "source_time": None,
            }
            for row, value in enumerate(values)
        ]
        self._generated_outputs["runtime"] = {}
        if context is not None:
            self.active_context = context
        if isinstance(inputs, torch.Tensor) and self.input_min is not None:
            xmin = inputs.min().item()
            xmax = inputs.max().item()
            if xmin < self.input_min - 1e-2 or xmax > self.input_max + 1e-2:
                import warnings
                warnings.warn(
                    f"Inference input range [{xmin:.4f}, {xmax:.4f}] "
                    f"outside training range [{self.input_min}, {self.input_max}]")
        try:
            yield
        finally:
            self.train_input = saved_input
            self.train_output = saved_output
            self.active_context = saved_context
            if had_runtime_addresses:
                self.source_addresses["runtime"] = saved_runtime_addresses
            else:
                self.source_addresses.pop("runtime", None)
            self._generated_outputs["runtime"] = saved_runtime_outputs

    def pushInput(self, token):
        """Append a token to train_input[0] during inference.

        For text-based AR inference, train_input is a list containing
        a single string.  Appends the predicted token for autoregressive
        generation.
        """
        if not isinstance(self.train_input, list) or len(self.train_input) == 0:
            raise TypeError(f"pushInput: unsupported train_input type {type(self.train_input)}")
        elem = self.train_input[0]
        if isinstance(elem, str):
            self.train_input[0] = elem + token
        elif isinstance(elem, torch.Tensor):
            chars = [chr(int(b) & 0xFF) for b in elem.tolist()]
            existing = "".join(chars).rstrip("\x00")
            self.train_input[0] = self.stringTensor(existing + token)
        else:
            raise TypeError(f"pushInput: unsupported element type {type(elem)}")

    def pushOutput(self, token):
        """Append a target to train_output[0] during inference.

        For text-based data, appends the token to the first output sentence.
        Not used during inference but provided for completeness.
        """
        if isinstance(self.train_output, list) and len(self.train_output) > 0:
            self.train_output[0] = self.train_output[0] + " " + token
        else:
            raise TypeError(f"pushOutput: unsupported train_output type {type(self.train_output)}")

    def shuffle(self):
        """Permute training inputs and outputs in unison.

        Uses a single random permutation so input / output pairs stay
        aligned. Works for both list and tensor data; validation /
        test splits are untouched.
        """
        rand_indx = torch.randperm(len(self.train_output))
        if isinstance(self.train_input, list):
            self.train_input  = [self.train_input[i] for i in rand_indx]
            self.train_output = [self.train_output[i] for i in rand_indx]
        else:
            self.train_input = self.train_input[rand_indx]
            self.train_output = self.train_output[rand_indx]
    def loadMNist(self):
        """Read MNIST train/test CSVs into per-pixel float tensors.

        Normalizes pixels by mean and std of the train split, builds
        one-hot label tensors, and mirrors the test split into the
        validation slot. Sets ``inputLength = 28 * 28``.
        """
        for name in ('mnist_train.csv', 'mnist_test.csv'):
            path = os.path.join(ProjectPaths.DATA_DIR, name)
            with open(path, 'rb') as source:
                if source.readline().startswith(b'version https://git-lfs.github.com/spec/'):
                    raise RuntimeError(
                        f'Git LFS content for {name} is not checked out; '
                        f'run git lfs pull --include=data/{name}.')
        df = pd.read_csv(os.path.join(ProjectPaths.DATA_DIR, 'mnist_train.csv'))
        train = df.values
        df = pd.read_csv(os.path.join(ProjectPaths.DATA_DIR, 'mnist_test.csv'))
        test = df.values
        self.train_input  = torch.tensor(train[:, 1:]/255.0, dtype=torch.float)
        mnistMean = torch.mean(self.train_input)
        self.train_input = self.train_input - mnistMean
        mnistSTD = torch.std(self.train_input)
        self.train_input = self.train_input / mnistSTD
        self.train_output = torch.zeros((train.shape[0],10), dtype=torch.float)
        for i, ndx in enumerate(train[:, 0]):
            self.train_output[i][ndx:ndx+1] = 1.0
        self.test_input  = torch.tensor(test[:, 1:]/255.0, dtype=torch.float)
        self.test_input  = (self.test_input - mnistMean) / mnistSTD
        self.test_output = torch.zeros((test.shape[0],10), dtype=torch.float)
        for i, ndx in enumerate(test[:, 0]):
            self.test_output[i][ndx:ndx+1] = 1.0
        self.validation_input  = torch.tensor(test[:, 1:]/255.0, dtype=torch.float)
        self.validation_output = torch.zeros((test.shape[0],10), dtype=torch.float)
        for i, ndx in enumerate(test[:, 0]):
            self.validation_output[i][ndx:ndx+1] = 1.0
        self.inputLength = 28 * 28
    def loadXOR(self):
        """Load a 4-sentence XOR toy dataset and hand off to ``processLM``.

        All three splits share the same four sentences and ``[0,1,1,0]``
        XOR labels. Used as the smallest end-to-end smoke test for the
        text pipeline.
        """
        if str(util.TheXMLConfig.get('architecture.data.dataType', default='embedding')) == 'numeric':
            inputs = torch.tensor([[0.,0.],[0.,1.],[1.,0.],[1.,1.]])
            outputs = torch.tensor([[0.],[1.],[1.],[0.]])
            for split in ('train', 'validation', 'test'):
                setattr(self, split+'_input', list(inputs.clone()))
                setattr(self, split+'_output', list(outputs.clone()))
            self.has_supervised_outputs = True
            return
        data = {
            "train": {
                "text": ["hello world", "hello there", "loving world", "loving there" ], # nPercepts = 3
                "label": [[0], [1], [1], [0]]
                #"label": [[0, 1], [1, 0], [1, 0], [0, 1]]
            },
            "validation": {
                "text": ["hello world", "hello there", "loving world", "loving there" ], # nPercepts = 3
                "label": [[0], [1], [1], [0]]
                #"label": [[0, 1], [1, 0], [1, 0], [0, 1]]
            },
            "test": {
                "text": ["hello world", "hello there", "loving world", "loving there" ], # nPercepts = 3
                "label": [[0], [1], [1], [0]]
                #"label": [[0, 1], [1, 0], [1, 0], [0, 1]]
            }
        }
        self.train_input      = data["train"]["text"]
        self.train_output      = data["train"]["label"]
        self.validation_input = data["validation"]["text"]
        self.validation_output = data["validation"]["label"]
        self.test_input       = data["test"]["text"]
        self.test_output       = data["test"]["label"]
        self.processLM(data)
    def loadGrammarLessons(self):
        """An explicit, annotated text curriculum for the existing grammars.

        Annotations are targets, never student input. The normal loader and
        runEpoch/runBatch path carry stable source rows to the scoring phase.
        Validation/test annotations are retained for evaluation but are not
        used by the training loss.
        """
        import json
        from pathlib import Path
        filename = util.TheXMLConfig.get(
            "architecture.data.grammarLessons")
        path = Path(filename)
        if not path.is_absolute():
            path = Path(__file__).resolve().parents[1] / "data" / path
        payload = json.loads(path.read_text())
        lessons = {split: list(payload[split]) for split in self.grammar_lessons}
        for split, rows in lessons.items():
            if any(not isinstance(row.get("text"), str) or "tree" not in row for row in rows):
                raise ValueError(f"invalid grammar lessons in {split}")
        self.processLM({split: {"text": [row["text"] for row in rows], "label": []}
                        for split, rows in lessons.items()})
        self.grammar_lessons = lessons
        self.source_manifest = {"dataset": "grammar", **_file_fingerprint(path)}

    def loadPhrases(self):
        """Tiny DET+noun / ADJ+noun phrase set for the idea-decoder round-trip
        (doc/old/2026-06-20-idea-decoder.md). Two-word phrases with shared
        vocabulary (DET the/a, ADJ black/red, nouns cat/dog/world) so the
        codebook learns the words and the grammar learns the DET/ADJ roles --
        the constituency the default xor 'sentences' (2 independent XOR
        features) lack. Label = DET-phrase 0 / ADJ-phrase 1 (incidental; the
        reconstruction loss is what drives the decode round-trip)."""
        phrases = ["the cat", "the dog", "the world", "a cat", "a dog",
                   "black cat", "black dog", "red cat"]
        labels = [[0], [0], [0], [0], [0], [1], [1], [1]]
        data = {
            "train":      {"text": phrases, "label": labels},
            "validation": {"text": phrases, "label": labels},
            "test":       {"text": phrases, "label": labels},
        }
        self.train_input       = data["train"]["text"]
        self.train_output      = data["train"]["label"]
        self.validation_input  = data["validation"]["text"]
        self.validation_output = data["validation"]["label"]
        self.test_input        = data["test"]["text"]
        self.test_output       = data["test"]["label"]
        self.processLM(data)

    def loadSubstitution(self):
        """Substitutability grid for the conceptual SBOW (word2vec) demonstration
        (doc/Mereology.md#mereological-algorithm / the conceptual-similarity
        layer): a FULL noun×verb
        grid, so every noun shares all verb-contexts and every verb shares all
        noun-contexts -- the distributional structure SBOW situates. After
        training, substitutable concepts should CO-LOCATE in similarity_codebook:
        nouns {cat,dog,bird} cluster, verbs {runs,eats,sleeps} cluster, and
        within-class cosine > cross-class cosine. Labels are incidental (the
        conceptual SBOW loss drives co-location, not the labels)."""
        nouns = ["cat", "dog", "bird"]
        verbs = ["runs", "eats", "sleeps"]
        texts = ["%s %s" % (n, v) for n in nouns for v in verbs]
        labels = [[i % 2] for i in range(len(texts))]
        data = {
            "train":      {"text": texts, "label": labels},
            "validation": {"text": texts, "label": labels},
            "test":       {"text": texts, "label": labels},
        }
        self.train_input       = data["train"]["text"]
        self.train_output      = data["train"]["label"]
        self.validation_input  = data["validation"]["text"]
        self.validation_output = data["validation"]["label"]
        self.test_input        = data["test"]["text"]
        self.test_output       = data["test"]["label"]
        self.processLM(data)

    def loadQueries(self):
        """Tiny yes/no parthood QA set for reasoning Phase C/E validation. Each
        item is an interrogative; label = 1 if the parthood holds under the
        MM_query_reasoning truthSet (socrates ⊑ human ⊑ mortal), else 0. The
        answer-policy loss (Phase C) is self-supervised from the truthSet store,
        not these labels -- this set drives the codebook to learn the words and
        is the serve/infer (Phase E) validation corpus."""
        texts = [
            "is socrates part of human",    # direct  -> true
            "is socrates part of mortal",   # 2-hop   -> true
            "is human part of mortal",      # direct  -> true
            "is mortal part of socrates",   # reversed -> false
            "is human part of socrates",    # reversed -> false
            "is socrates part of stone",    # no chain -> false
        ]
        labels = [[1], [1], [1], [0], [0], [0]]
        data = {
            "train":      {"text": texts, "label": labels},
            "validation": {"text": texts, "label": labels},
            "test":       {"text": texts, "label": labels},
        }
        self.train_input       = data["train"]["text"]
        self.train_output      = data["train"]["label"]
        self.validation_input  = data["validation"]["text"]
        self.validation_output = data["validation"]["label"]
        self.test_input        = data["test"]["text"]
        self.test_output       = data["test"]["label"]
        self.processLM(data)

    def loadSequences(self):
        """Multi-sentence DOCUMENTS for inter-sentence prediction (the L_inter
        MSE + InfoNCE contrastive next-idea terms). Each row is ONE LONG document
        of '. '-delimited sentences over a shared vocab. Two preconditions for
        the discourse end-state chain to span sentences (so the next-idea loss
        fires): (1) the BYTE cursor (this config sets <lexer>byte</lexer>) keeps
        the document in one stream -- a trial cursor resets the chain every tick;
        (2) each document must EXCEED the byte slab width (InputSpace nIdeas, ~1024)
        so it is walked over MULTIPLE ticks -- one end-state per tick, the chain
        accumulating to >=2 before the document-boundary reset. A short document
        collapses to a single tick / single end-state and never trains the
        predictor. So each base pattern is repeated to ~1600 bytes."""
        bases = ["the cat sat. the dog ran. ",
                 "the dog sat. the cat ran. ",
                 "the cat ran. the dog sat. ",
                 "the dog ran. the cat sat. "]
        docs = [(b * 64).strip() for b in bases]   # ~1600 bytes each (> slab)
        labels = [[0], [0], [0], [0]]
        data = {
            "train":      {"text": docs, "label": labels},
            "validation": {"text": docs, "label": labels},
            "test":       {"text": docs, "label": labels},
        }
        self.train_input       = data["train"]["text"]
        self.train_output      = data["train"]["label"]
        self.validation_input  = data["validation"]["text"]
        self.validation_output = data["validation"]["label"]
        self.test_input        = data["test"]["text"]
        self.test_output       = data["test"]["label"]
        self.processLM(data)

    def loadFelt(self):
        """Keep the native scene, question index and document address for every row."""
        from felt_world_corpus import FELT, load, rows
        from training_corpus import sha256_file
        manifest = FELT / 'manifest.json'
        files = json.loads(manifest.read_text())['files']
        payload, targets, addresses = {}, {}, {}
        for part in ('train', 'validation', 'test'):
            payload[part], targets[part], addresses[part] = [], [], []
            for entry in files:
                for document in load(entry['category'], part):
                    inputs, question, answer = rows(document)
                    for i, item in enumerate(inputs):
                        addresses[part].append(dict(split=part, row=len(payload[part]),
                            document=document.key, sentence=i, char_start=0,
                            char_end=len(item['text']), external_id=None, source_time=None))
                        payload[part].append(item)
                        targets[part].append(answer if i == question else None)
        self.source_manifest = dict(dataset='felt', content_sha256=sha256_file(manifest))
        self.processLM({k: dict(text=[r['text'] for r in group],label=[])
                        for k, group in payload.items()})
        for part, group in payload.items():
            setattr(self, part+'_input', group)
        self.text_answers = targets
        self.has_supervised_outputs = True
        self.source_addresses = addresses

    def loadMathChain(self, dat=None):
        """Opaque-word worked corpus; labels are text, never numeral vectors."""
        self.__dict__.pop('math_range', None)
        self.__dict__.pop('math_problems', None)
        self.refresh_math_chain(answer_line=True)

    def refresh_math_chain(self, *, answer_line=True):
        """Restore the frozen grade order and the requested answer supervision.

        Exact records stay on this data/evaluation owner. Only the ordinary
        sentence strings, document addresses and separately held labels reach
        the learner. Validation/test sources stop at the question.
        """
        from math_chain_corpus import flatten
        from pathlib import Path
        from math_chain_corpus import frozen_documents
        presentations = frozen_documents(Path(__file__).resolve().parents[1] / 'data/math')
        if not answer_line:
            from dataclasses import replace
            presentations['train'] = [replace(doc, sentences=doc.sentences[:-1])
                if doc.sentences[-1].startswith('the answer is ') else doc
                for doc in presentations['train']]
        flat = {name: flatten(documents, supplied=answer_line and name == 'train')
                for name, documents in presentations.items()}
        self.source_manifest = dict(dataset='math_chain')
        self.processLM({name: dict(text=flat[name][0], label=[])
                        for name in ('train', 'validation', 'test')})
        self.text_answers = {name: values[1] for name, values in flat.items()}
        self.has_supervised_outputs = any(value is not None
                                          for value in self.text_answers['train'])
        self.math_chain_documents = presentations
        for name, (texts, _targets, addresses) in flat.items():
            self.source_addresses[name] = [dict(address, split=name) for address in addresses]
            if name == 'beyond':
                self.beyond_input = texts
                self.beyond_output = [torch.zeros(1) for _ in texts]

    def loadMath(self, dat=None):
        """Exact dependency-arithmetic / linear-constraint problems
        (doc/specs/2026-09-09-mathematical-thinking.md section 4).

        Each presentation is one problem surface (premises, distractors and
        the ``what is q ?`` clause, premise order shuffled); the label is the
        one-hot answer over ``[0, R)``, so ``Data.what(What.supervised(row))``
        returns it and ``has_supervised_outputs`` is true.  Splits partition
        problems by dependency STRUCTURE; the held-out test depths appear
        only in ``test``; positions are assigned independently of answers.
        The generated ``Problem`` records (solver order, chain, structure)
        stay on ``self.math_problems`` for the evaluation-side verifier;
        they are never part of a presentation.

        ``dat`` is the parsed ``<data>`` block: ``mathRange`` (64),
        ``mathDepths`` ("1,2,3"; a "1-3" range is also accepted from
        Python callers, but the XML loader evaluates it), ``mathTestDepths`` ("4,5,6"),
        ``mathDistractors`` (2), ``mathStage`` (1; 0 = direct arithmetic
        ``a op b`` with the value as the answer, split by unseen operand
        pairs), ``mathOperators`` ("add"; comma list of add / sub / mul, or ``succ`` --
        the successor "n plus one", every fact trained),
        ``mathSeed`` (0), ``mathProblems`` (256).
        """
        from exact import (MathProblemGenerator, split_by_structure,
                           split_by_surface)

        dat = dat or {}

        def _int(key, default):
            value = dat.get(key, default)
            if value is None or value == "":
                value = default
            try:
                return int(value)
            except (TypeError, ValueError):
                return int(default)

        def _depths(key, default):
            # Comma lists ("1,2,3") or ranges ("1-3"); the XML loader may
            # evaluate "1-3" arithmetically, so a bare (even negative)
            # integer is read as that single depth's magnitude.
            raw = dat.get(key, default)
            if isinstance(raw, (int, float)):
                return (max(1, abs(int(raw))),)
            raw = str(raw or default)
            out = []
            for part in raw.replace(";", ",").split(","):
                part = part.strip()
                if not part:
                    continue
                if "-" in part.strip("-"):
                    lo, hi = part.strip("-").split("-", 1)
                    out.extend(range(int(lo), int(hi) + 1))
                else:
                    out.append(max(1, abs(int(part))))
            return tuple(out) or (1,)

        R = _int("mathRange", 64)
        depths = _depths("mathDepths", "1,2,3")
        test_depths = _depths("mathTestDepths", "4,5,6")
        max_d = _int("mathDistractors", 2)
        stage = _int("mathStage", 1)
        seed = _int("mathSeed", 0)
        count = _int("mathProblems", 256)
        operators = tuple(o.strip() for o in str(dat.get("mathOperators", "add")
                                                  or "add").split(",") if o.strip())
        gen = MathProblemGenerator(seed=seed, range=R, depths=depths,
                                   distractors=tuple(range(max_d + 1)),
                                   stage=stage, operators=operators)
        problems = gen.problems(count)
        if stage == 1 and test_depths:
            deep = MathProblemGenerator(seed=seed + 1, range=R, depths=test_depths,
                                        distractors=tuple(range(max_d + 1)),
                                        stage=stage)
            problems += deep.problems(max(1, count // 4))
        if stage == 0 and operators == ("succ",):
            # The successor map is a finite set of facts (the counting
            # sequence); every fact is trained and the same facts are the
            # evaluation -- generalization is tested later by iterated
            # succession on unseen (a, b) pairs.
            splits = {"train": list(problems),
                      "validation": list(problems[: max(1, len(problems) // 8)]),
                      "test": list(problems[: max(1, len(problems) // 4)])}
        elif stage == 0:
            # Direct arithmetic: hold out unseen operand PAIRS.
            splits = split_by_surface(problems)
        else:
            splits = split_by_structure(problems, train_depths=depths)
        # Presentation positions are independent of answers: a seeded
        # shuffle per split, never sorted by anything the answer determines.
        order_rng = random.Random(seed + 7)
        for name in ("train", "validation", "test"):
            order_rng.shuffle(splits[name])
        # Never leave a split empty (tiny counts in tests): fall back to the
        # train problems for a missing validation / test split.
        for name in ("validation", "test"):
            if not splits[name]:
                splits[name] = list(splits["train"][: max(1, len(splits["train"]) // 4)])
        if not splits["train"]:
            splits["train"] = list(problems[: max(1, len(problems) // 2)])
        self.math_problems = {k: list(v) for k, v in splits.items()}
        self.math_range = R

        def onehot(n):
            row = [0.0] * R
            row[int(n)] = 1.0
            return row

        data = {
            name: {"text": [p.surface() for p in splits[name]],
                   "label": [onehot(p.answer) for p in splits[name]]}
            for name in ("train", "validation", "test")
        }
        self.train_input       = data["train"]["text"]
        self.train_output      = data["train"]["label"]
        self.validation_input  = data["validation"]["text"]
        self.validation_output = data["validation"]["label"]
        self.test_input        = data["test"]["text"]
        self.test_output       = data["test"]["label"]
        self.processLM(data)

    def loadXML(self, path, *, split='train', targets=True):
        """Load complete WikiOracle conversations; answers stay loss-side."""
        from pathlib import Path
        conversations = read_conversations(path, validity=True)
        texts, answers, addresses, scenes, trusts = [], [], [], [], []
        for document, turns in enumerate(conversations):
            for sentence, turn in enumerate(turns):
                row = len(texts)
                texts.append(turn['text'])
                answers.append(turn.get('target') if targets else None)
                scenes.append(turn.get('scene'))
                trusts.append(turn['trust'])
                addresses.append(dict(split=split, row=row, document=document,
                    sentence=sentence, document_key=(str(Path(path).resolve()), document),
                    char_start=0, char_end=len(turn['text'])))
        if not texts:
            raise ValueError('XML dataset has no turns')
        setattr(self, split + '_input', texts)
        setattr(self, split + '_output', [torch.zeros(1) for _ in texts])
        self.text_answers = {split: answers}
        self.has_supervised_outputs = targets and any(x is not None for x in answers)
        self.source_addresses[split] = addresses
        self.xml_scenes = {split: scenes}
        self.xml_trust = {split: trusts}
        self.xml_valence = {split: [turn['valence'] for turns in conversations for turn in turns]}
        self.xml_observed = {split: [t["observed"] for turns in conversations for t in turns]}
        self.source_manifest = dict(dataset='xml', path=str(Path(path).resolve()),
                                    content_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest())

    def loadInline(self, dat):
        """Load dataset from inline XML ``<input use="...">`` / ``<output use="...">`` elements.

        ``dat`` is the parsed ``<data>`` dict.  ``<input>`` and ``<output>``
        children with a ``use`` attribute carry pipe-separated sentence strings
        and numeric labels respectively::

            <input use="train">zero xor zero|zero xor one|one xor zero|one xor one</input>
            <output use="train">0|1|1|0</output>

        Missing ``use="validation"`` falls back to the test split.

        When the ``<data>`` block has no ``<input>`` children at all
        (``<dataset>inline</dataset>`` standalone), a deterministic
        random sentence corpus is synthesized so probe / smoke configs
        like ``data/idempotent.xml`` can drive the pipeline end-to-end
        without authoring a payload. The random vocabulary is just
        ``tok0 ... tok7``; labels are ``0`` / ``1`` alternating.
        """
        def _items(key):
            v = dat.get(key, [])
            return v if isinstance(v, list) else [v]

        def _get_split(items, use_val):
            for item in items:
                if isinstance(item, dict) and item.get("use") == use_val:
                    return str(item.get("_", ""))
            return ""

        def _parse_pipe(text):
            return [s.strip() for s in text.split("|") if s.strip()]

        def _parse_labels(raw):
            result = []
            for v in raw:
                try:
                    result.append([float(v)])
                except ValueError:
                    result.append([0.0])
            return result

        inputs  = _items("input")
        outputs = _items("output")

        train_texts  = _parse_pipe(_get_split(inputs,  "train"))
        test_texts   = _parse_pipe(_get_split(inputs,  "test"))
        val_texts    = _parse_pipe(_get_split(inputs,  "validation")) or test_texts

        train_labels = _parse_labels(_parse_pipe(_get_split(outputs, "train")))
        test_labels  = _parse_labels(_parse_pipe(_get_split(outputs, "test")))
        val_labels   = _parse_labels(_parse_pipe(_get_split(outputs, "validation"))) or test_labels

        if not (train_texts or test_texts or val_texts):
            # Standalone <dataset>inline</dataset> with no <input> /
            # <output> children. Synthesize a deterministic random
            # corpus so probe configs (idempotent.xml etc.) can drive
            # the full forward / reverse pipeline.
            train_texts, train_labels = self._synthetic_inline_split(seed=0,  n=16)
            val_texts,   val_labels   = self._synthetic_inline_split(seed=1,  n=4)
            test_texts,  test_labels  = self._synthetic_inline_split(seed=2,  n=4)

        data = {
            "train":      {"text": train_texts, "label": train_labels},
            "validation": {"text": val_texts,   "label": val_labels},
            "test":       {"text": test_texts,  "label": test_labels},
        }
        self.processLM(data)

    @staticmethod
    def _synthetic_inline_split(seed, n, vocab_size=8, sentence_len=4):
        """Deterministic random sentences + alternating 0/1 labels.

        Used as the auto-fallback when ``<dataset>inline</dataset>``
        appears without ``<input>`` / ``<output>`` children.
        """
        import random
        rng = random.Random(seed)
        vocab = [f"tok{i}" for i in range(vocab_size)]
        texts = []
        labels = []
        for i in range(n):
            sentence = " ".join(rng.choice(vocab) for _ in range(sentence_len))
            texts.append(sentence)
            labels.append([float(i % 2)])
        return texts, labels
    def loadShards(self, num_shards, max_docs, shard_dir,
                   random_shards=False, max_tokens=None,
                   max_sentence_words=None):
        """Load training text from FineWeb-EDU parquet shards.

        Uses the same shard infrastructure as embed.py so the model trains
        on the same corpus that produced the word embeddings. Documents
        are kept in canonical shard order so ``SentenceStreamDataset`` can
        produce contiguous streams.
        """
        if shard_dir is None:
            shard_dir = os.path.join(ProjectPaths.DATA_DIR, "fineweb")
        # Resolve relative paths against project root
        if not os.path.isabs(shard_dir):
            shard_dir = os.path.join(ProjectPaths.PROJECT_DIR, shard_dir)

        print(f"Loading text: {num_shards} shard(s), max {max_docs} docs "
              f"from {shard_dir}")
        shard_paths = get_shard_paths(
            shard_dir, num_shards=num_shards,
            random_select=bool(random_shards))
        if not shard_paths:
            raise RuntimeError(f"No shards found in {shard_dir}. "
                               "Run 'make basic_data' first.")
        self.source_manifest = {
            "dataset": "text",
            "corpus": "karpathy/fineweb-edu-100b-shuffle",
            "source": BASE_URL,
            "shards": [_file_fingerprint(path) for path in shard_paths],
            "max_docs": int(max_docs) if max_docs is not None else None,
            "max_tokens": (int(max_tokens)
                           if max_tokens is not None else None),
            "max_sentence_words": (
                int(max_sentence_words)
                if max_sentence_words is not None else None),
            "random_shards": bool(random_shards),
            "split": "document_mod10_8_1_1",
        }

        # Split by DOCUMENT before sentence expansion.  The old sentence-level
        # slice leaked boundary documents across train/eval. FineWeb shards are
        # already shuffled, so a stable 8/1/1 block assignment preserves order
        # and keeps every document in exactly one split. Consume the parquet
        # iterator once rather than first materializing a second ``docs`` list.
        # Sentence rows remain resident because SentenceStreamDataset requires
        # random access for its contiguous streams.
        # Each item in the resulting list is one sentence -- the unit the
        # SentenceStreamDataset feeds per row in trial-cursor mode, and
        # the unit the word-lexer tokenizes downstream. Sentence-sized
        # rows fit comfortably in the InputSpace slab (typically 5-30
        # word tokens vs. ~3000 for a full document under the per-char
        # whitespace/punct lexer).
        from util import parse
        split_sentences = {"train": [], "validation": [], "test": []}
        split_addresses = {"train": [], "validation": [], "test": []}
        docs_seen = 0
        overlong_sentences = 0
        for doc_idx, doc in enumerate(
                iter_documents(shard_paths, max_docs=max_docs)):
            residue = doc_idx % 10
            split = ("train" if residue < 8 else
                     "validation" if residue == 8 else "test")
            for sentence_idx, (sent_text, char_start) in enumerate(
                    parse(doc, lex='sentences')):
                if sent_text.strip():
                    if max_sentence_words is not None:
                        n_bytes = len(sent_text.encode("utf-8"))
                        if n_bytes > int(max_sentence_words):
                            # Whole-sentence contract: exclude the rare
                            # outlier rather than clipping it into a
                            # semantically incomplete training example.
                            overlong_sentences += 1
                            continue
                    if max_tokens is not None:
                        if len(sent_text.encode("utf-8")) > int(max_tokens):
                            overlong_sentences += 1
                            continue
                    row = len(split_sentences[split])
                    split_sentences[split].append(sent_text)
                    split_addresses[split].append({
                        "split": split,
                        "row": row,
                        # ``doc_idx`` is canonical across the ordered shard
                        # manifest, hence unambiguous inside this corpus
                        # snapshot even when multiple shards are loaded.
                        "document": int(doc_idx),
                        "sentence": int(sentence_idx),
                        "char_start": int(char_start),
                        "char_end": int(char_start) + len(sent_text),
                        # The FineWeb-Edu shard schema contains only text.
                        # DOI/date remain optional aliases, not fabricated
                        # coordinates.
                        "external_id": None,
                        "source_time": None,
                    })
            docs_seen += 1

        if docs_seen == 0:
            raise RuntimeError("No documents found in shards.")
        n = sum(len(v) for v in split_sentences.values())
        if n == 0:
            raise RuntimeError("No sentences found after splitting documents.")

        train_texts = split_sentences["train"]
        val_texts = split_sentences["validation"]
        test_texts = split_sentences["test"]

        data = {
            "train":      {"text": train_texts, "label": []},
            "validation": {"text": val_texts,   "label": []},
            "test":       {"text": test_texts,  "label": []},
        }

        dropped = (
            f", dropped {overlong_sentences} whole sentences over "
            f"{int(max_sentence_words)} words"
            if max_sentence_words is not None else "")
        print(f"Loaded {docs_seen} docs -> {n} sentences "
              f"({len(train_texts)} train, {len(val_texts)} val, "
              f"{len(test_texts)} test){dropped}")
        self.processLM(data)
        self.source_addresses = split_addresses
    def processLM(self, data):
        """Stash text splits as lists; tensorize labels eagerly when numeric.

        Inputs are kept as raw strings (tensorized lazily in
        ``prepInput``). Labels with string values become an LM target
        deferral (``_lm_labels``), numeric labels become per-row float
        tensors. Missing labels produce zero-tensor sentinels sized
        for OutputSpace.
        """
        train_tokens      = data["train"]["text"]
        train_labels      = data["train"]["label"]
        validation_tokens = data["validation"]["text"]
        validation_labels = data["validation"]["label"]
        test_tokens       = data["test"]["text"]
        test_labels       = data["test"]["label"]

        self.combinedTokens = train_tokens + validation_tokens + test_tokens
        self.combinedTokens = list(set(self.combinedTokens))

        # Store raw strings -- tensorized lazily in prepInput()
        self.train_input  = list(train_tokens)
        self.validation_input  = list(validation_tokens)
        self.test_input  = list(test_tokens)

        # Text datasets without immutable shard fingerprints still need a
        # stable snapshot identity. Hash the exact split/row/text sequence;
        # loader limits remain outside this intrinsic source version.
        manifest = dict(self.source_manifest or {})
        text_values = (
            self.train_input + self.validation_input + self.test_input
        )
        if ("shards" not in manifest
                and "content_sha256" not in manifest
                and all(isinstance(value, (str, bytes, bytearray))
                        for value in text_values)):
            digest = hashlib.sha256()
            for split, values in (
                    ("train", self.train_input),
                    ("validation", self.validation_input),
                    ("test", self.test_input)):
                digest.update(split.encode("utf-8") + b"\0")
                for value in values:
                    payload = (
                        value.encode("utf-8")
                        if isinstance(value, str) else bytes(value)
                    )
                    digest.update(len(payload).to_bytes(8, "big"))
                    digest.update(payload)
            manifest["content_sha256"] = digest.hexdigest()
            self.source_manifest = manifest

        # Non-FineWeb datasets still receive an objective address. Loaders
        # with richer provenance replace this table after processLM returns.
        self.source_addresses = {}
        for split, values in (
                ("train", self.train_input),
                ("validation", self.validation_input),
                ("test", self.test_input)):
            self.source_addresses[split] = [
                {
                    "split": split,
                    "row": row,
                    "document": row,
                    "sentence": 0,
                    "char_start": 0,
                    "char_end": (
                        len(value) if isinstance(value, str) else 0
                    ),
                    "external_id": None,
                    "source_time": None,
                }
                for row, value in enumerate(values)
            ]

        # For masked LM, labels are target word strings -- store for later
        # conversion to embedding vectors by prepare_lm_targets().
        # For non-LM tasks, labels are numeric lists.
        if not train_labels:
            # No labels provided: sentinel outputs for OutputSpace sizing.
            self.train_output = [torch.zeros(1) for _ in train_tokens]
            self.validation_output = [torch.zeros(1) for _ in validation_tokens]
            self.test_output = [torch.zeros(1) for _ in test_tokens]
            self._lm_labels = None
            self.has_supervised_outputs = False
        elif isinstance(train_labels[0], str):
            self._lm_labels = {
                "train": list(train_labels),
                "validation": list(validation_labels),
                "test": list(test_labels),
            }
            # Placeholder until embeddings are available
            self.train_output = [torch.zeros(1) for _ in train_labels]
            self.validation_output = [torch.zeros(1) for _ in validation_labels]
            self.test_output = [torch.zeros(1) for _ in test_labels]
            self.has_supervised_outputs = False
        else:
            self._lm_labels = None
            self.has_supervised_outputs = True
            # ``torch.as_tensor`` is tensor-aware: for tensor inputs it
            # avoids the "copy-construct from a tensor" deprecation
            # warning that ``torch.tensor`` triggers; for list inputs it
            # builds a new tensor like ``torch.tensor`` does.
            self.train_output = [torch.as_tensor(l, dtype=torch.float) for l in train_labels]
            self.validation_output = [torch.as_tensor(l, dtype=torch.float) for l in validation_labels]
            self.test_output = [torch.as_tensor(l, dtype=torch.float) for l in test_labels]

    def tokenize(self, TheLanguageModel):
        """Replace each split's text with ``TheLanguageModel.tokenize`` output.

        Used when the consumer wants per-document token id lists rather
        than raw strings (e.g., when the embedding pipeline does the
        tokenization upstream of the model).
        """
        self.train_input      = TheLanguageModel.tokenize(self.train_input)
        self.validation_input = TheLanguageModel.tokenize(self.validation_input)
        self.test_input       = TheLanguageModel.tokenize(self.test_input)

    def data_loader(self, split, num_streams, num_workers=0,
                    prefetch_factor=None, pin_memory=False,
                    slab_bytes=None):
        """Return a DataLoader over the given split as B contiguous streams.

        ``split`` selects one of ``train`` / ``validation`` / ``test``.
        ``num_streams`` is the effective batch size. It is capped at the
        number of available items so callers never need to worry about
        tiny eval splits (``batchSize=10`` on a 4-item XOR test set yields
        one batch of 4 rows). ``num_workers`` and ``prefetch_factor`` are
        forwarded to ``torch.utils.data.DataLoader``. The dataset self-
        batches (yields ``(inputs, outputs)`` per step), so
        ``batch_size=None`` on the DataLoader.

        ``slab_bytes`` (optional): when set, enables the rolling-cursor
        path on the returned dataset (see ``SentenceStreamDataset.next_tick``).
        Callers that drive the cursor directly (``ds.next_tick()``) bypass
        the DataLoader-yielded batches; ``num_workers`` / ``prefetch_factor``
        only affect the legacy ``__iter__`` path.
        """
        # ``runtime`` is the transient inference split that ``runtime_batch``
        # stages into ``train_input`` / ``train_output`` (there is no separate
        # ``runtime_*`` attribute); map it to those so a runtime/inference
        # epoch (``runEpoch(split="runtime")``) drives the staged data.
        eff_split = "train" if split == "runtime" else split
        inputs = getattr(self, f"{eff_split}_input")
        outputs = getattr(self, f"{eff_split}_output", None)
        n = (inputs.shape[0] if isinstance(inputs, torch.Tensor)
             else len(inputs))
        if n == 0:
            raise RuntimeError(
                f"data_loader: {eff_split}_input is empty -- "
                "load() before building a loader"
            )
        fixed_width = split != 'runtime' and (self.source_manifest or {}).get('dataset') == 'xml'
        streams = max(1, num_streams if fixed_width else min(num_streams, n))
        addresses = self.source_addresses.get(str(split), ())
        document_ids = ([address["document"] for address in addresses]
                        if len(addresses) == n else None)
        if (self.source_manifest or {}).get('dataset') == 'curriculum' and split != 'runtime':
            from Corpus import CurriculumStreamDataset
            ds = CurriculumStreamDataset(inputs, num_streams=streams,
                outputs=outputs, slab_bytes=slab_bytes, document_ids=document_ids,
                stages=[address['stage'] for address in addresses])
            ds.source_token = hashlib.sha256(json.dumps(self.source_manifest,
                sort_keys=True, separators=(',', ':')).encode()).hexdigest()
        else:
            ds = SentenceStreamDataset(inputs, num_streams=streams,
                                       outputs=outputs,
                                       slab_bytes=slab_bytes,
                                       document_ids=document_ids, fixed_width=fixed_width)

        if fixed_width:
            ds.targets = self.text_answers.get(eff_split, ())
            ds.scenes = self.xml_scenes[eff_split]
            ds.has_scenes = any(scene is not None for scene in ds.scenes)
        self._address_cursor, self._address_split = ds, str(split)
        kwargs = {"batch_size": None, "num_workers": num_workers,
                  "pin_memory": pin_memory}
        if num_workers > 0 and prefetch_factor is not None:
            kwargs["prefetch_factor"] = prefetch_factor
        return DataLoader(ds, **kwargs)
    def data(self):
        """Return the train / validation / test splits as a nested dict.

        Mirrors the input layout that ``processLM`` consumes. Useful for
        debugging or for handing the structured view to another loader.
        """
        data = {
            "train": {
                "text": self.train_input,
                "label": self.train_output
            },
            "validation": {
                "text":self.validation_input,
                "label": self.validation_output
            },
            "test": {
                "text": self.test_input,
                "label": self.test_output
            }
        }
    def getEmbeddingSize(self):
        """Return ``(input_size, output_size)`` for embedding layer sizing."""
        return self.getInputSize(), self.getOutputSize()
    def getInputSize(self):
        """Return per-input vector length (string -> inputLength; else dim 0).

        Strings use the fixed ``self.inputLength`` byte buffer; tensor
        rows report their leading dim. Assumes the split is non-empty.
        """
        if len(self.train_input) and isinstance(self.train_input[0], str):
            return self.inputLength
        inputEmbeddingSize  = self.train_input[0].shape[0]
        return inputEmbeddingSize
    def getOutputSize(self):
        """Return per-output vector length (first item's leading dim).

        Assumes ``self.train_output`` is a non-empty list of tensors.
        """
        outShape = len(self.train_output)
        outputEmbeddingSize = self.train_output[0].shape[0]
        return outputEmbeddingSize
    def prepare_lm_targets(self, embedding):
        """Convert word-string labels to embedding vectors for masked LM training.

        Called after InputSpace creates the Embedding, so word vectors are available.
        Each target word is looked up in the CBOW vocabulary; unknown words get
        a zero vector (the model should learn to predict known words).

        Args:
            embedding: An Embedding instance with pretrain.key_to_index and _emb weights.
        """
        if self._lm_labels is None:
            return
        weights = embedding.wv._vectors  # (vocab_size, vec_size)
        vec_size = weights.shape[1]
        vocab_size = weights.shape[0]

        def words_to_embeddings(word_list):
            """Look up each word in the CBOW vocabulary, return L2-normalized vectors.

            Unknown words emit a zero vector. The lookup is detached and
            cloned so later optimizer steps cannot move the targets out
            from under the loss.
            """
            targets = []
            for word in word_list:
                w = word.lower()
                if w in embedding.pretrain.key_to_index:
                    idx = embedding.pretrain.key_to_index[w]
                    # These tensors are labels, not a differentiable target path.
                    # Snapshot the current embedding row so later optimizer steps do
                    # not silently move the targets.
                    v = F.normalize(weights[idx].detach().clone(), p=2, dim=0)
                else:
                    v = torch.zeros(vec_size, device=weights.device)
                targets.append(v)
            return targets

        self.train_output = words_to_embeddings(self._lm_labels["train"])
        self.validation_output = words_to_embeddings(self._lm_labels["validation"])
        self.test_output = words_to_embeddings(self._lm_labels["test"])
        print(f"LM targets: {len(self.train_output)} train, "
              f"{len(self.validation_output)} val, "
              f"{len(self.test_output)} test "
              f"(embedding dim={vec_size})")
        self._lm_labels = None  # free memory

    def stringTensor(self, string):
        """ASCII-encode ``string`` into a fixed-length ``int8`` tensor.

        Non-ASCII chars (smart quotes, accents) are replaced. The
        result is truncated or NULL-padded to ``self.inputLength`` so
        downstream callers can stack across rows.
        """
        # Encode to ASCII, replacing non-ASCII chars (smart quotes, accents, etc.)
        ascii_values = list(string.encode('ascii', errors='replace'))[:self.inputLength]
        # Force CPU: this is a host string->bytes encode. A default-device
        # mode (e.g. MPS) would otherwise place it on-device, so the
        # lexer's host-token carry (residual A) would still round-trip
        # through the GPU. Callers move to the device explicitly when
        # they need it (prepInput stacks then `.to(device)`).
        tensor = torch.tensor(ascii_values, dtype=torch.int8, device='cpu')
        if tensor.size(0) < self.inputLength:
            # Pad with NULL (0) -- input buffer is variable-length, null-terminated
            tensor = F.pad(tensor, (0, self.inputLength - tensor.size(0)), 'constant', 0)
        return tensor

TheData = Data()

def read_conversations(path, *, validity=False):
    """Read text and optional sparse 32×32×1 scenes without interpreting labels.

    A scene uses JSON pixels ``[x,y,z,intensity]``; intensities are 0..255.
    Each conversation is an independent episode, each turn an atomic input.
    """
    from xml.etree import ElementTree as ET
    import math
    root = ET.parse(path).getroot()
    result = []
    for conversation in root.findall('.//conversation'):
        turns = []
        for turn in conversation.findall('turn'):
            trust = float(turn.get('trust', '1.0'))
            if not math.isfinite(trust) or not 0 <= trust <= 1:
                raise ValueError('turn trust must be finite and in [0,1]')
            valence = float(turn.get('valence', '0.0'))
            if not math.isfinite(valence) or not -1. <= valence <= 1.:
                raise ValueError('turn valence must be finite and in [-1, 1]')
            item = dict(valence=valence, text=turn.findtext('text', default=turn.text or '').strip(), trust=trust)
            if validity:
                item["observed"] = "valence" in turn.attrib
            scene = turn.find('scene')
            if scene is not None:
                if scene.get('shape', '32 32 1') != '32 32 1':
                    raise ValueError('XML scenes require shape 32 32 1')
                pixels = json.loads(scene.text or '[]')
                places = set()
                for pixel in pixels:
                    if len(pixel) != 4:
                        raise ValueError('a scene pixel has x, y, z and intensity')
                    x, y, z, level = pixel
                    if (any(type(v) is not int for v in (x, y, z)) or
                            not (0 <= x < 32 and 0 <= y < 32 and z == 0) or
                            not math.isfinite(level) or not 0 <= level <= 255 or
                            (x, y, z) in places):
                        raise ValueError('invalid or duplicate scene pixel')
                    places.add((x, y, z))
                item['scene'] = pixels
            target = turn.find('target')
            if target is None:
                target = turn.find('response')
            if target is not None:
                item['target'] = (float(target.text) if target.get('type') == 'number'
                                  else target.text or '')
                if target.get('place') is not None:
                    from What import PlacedText
                    item['target'] = PlacedText(item['target'], int(target.get('place')))
            turns.append(item)
        if not turns:
            raise ValueError('empty conversation')
        result.append(turns)
    if not result:
        raise ValueError('dataset requires conversation elements')
    return result
