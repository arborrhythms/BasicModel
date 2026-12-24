# CPU overlap and shared tree work

Review proposal for Gemini, based on `599353d02`. The probes change no training
defaults. Keep the current update boundary. The objective is more words per
elapsed second while retaining the same student, examples and decisions.

## Observation ownership after the experiment

The boundary fix in `e4c314a56` supersedes the preparation-only proposal
below. A fresh PartSpace input dictionary describes one batch of observations.
Each valid word group in each lane gets its own opportunity to bind. Equal
spellings, equal vectors and reused tensor storage do not collapse groups.
The stem owns occurrence counts. The repeated work measured here was
`Interpret.observe_form` and downstream resolution, so the lookup multiplier
alone cannot establish a multiplier on learned frequency or weights.

* With one or more ending documents, the first eligible stage-zero hard reset
  completes the batch scan and marks that input consumed. The remaining hard
  resets retain their document callbacks. All lanes share the scan even if
  only one document ends.
* With completed sentences and no ending document, the soft dispatch consumes
  the input before a new embedding can replace it. The same frozen-learning
  restriction applies. Missing or misaligned inputs do not claim completion.
* Completed non-EOS lanes share one STM and clause reset per distinct tree.
  Each conceptual stage clears its own percept scratch. Other spaces retain
  their per-row soft calls. Hard resets stay separate to preserve teardown
  order. The regression compares every STM tensor and the clause view with
  serial clearing, including untouched lanes.

See the [paired boundary measurements](../Testing.md#one-auto-binding-pass-per-input).

## What the paired run tells us

On ArborStudio, moving the ordered MemberCut loop to a worker freed about
297 ms of caller CPU per warm brick. The brick itself shortened by just 15 ms.
Background CPU load was lower during the second arm. Keep the worker opt-in.
The best immediate experiment is to reduce repeated reset work and measure
how much of the resulting gap remains available for useful CPU work.

| Warm mean, nine measured bricks | Inline | Worker |
| --- | ---: | ---: |
| Caller CPU inside batch, seconds | 2.252 | 1.955 |
| Process CPU inside batch, seconds | 2.917 | 2.891 |
| MLX execute, seconds | 1.961 | 1.952 |
| Other time inside batch, seconds | 2.044 | 2.038 |
| Gap before batch, seconds | 0.564 | 0.553 |
| Batch-only words/s | 245.78 | 246.69 |
| Words/s including gaps | 215.43 | 216.65 |

The [benchmark](../../test/bench_tree_pump.py) times each synchronized
`runBatch` call. For sustained training use completed words from bricks 1–9
divided by the interval from the end of brick 0 through the end of brick 9.
That includes reporting, setup and the nine gaps. The final synchronization
averaged 2.4 ms. MLX execute includes submission and a wait. The remaining
time includes MPS work and waits, so its duration is not a CPU work budget.
The elapsed rate here excludes initial warmup and final teardown.

The job averaged about 0.73 CPU cores inside each batch on a 14-core host.
That leaves room to test one CPU worker. There is no evidence that assigning
all the remaining cores would help. Of 20 input deliveries per arm, 19 were
already submitted by receive time. Input encoding did not overlap a timed
batch in this trace. Increasing the existing two input workers is low priority.

## CPU work during the scan

1. At a successful boundary capture a bounded, immutable host snapshot of
   changed metadata. Include store identity, generation, address domain,
   topology revision and the last applied write sequence. Use copies of
   already available host data. Measure the cost of any additional transfer.
2. During the next scan allow one outstanding job to prepare a derived view
   or index. The worker owns its buffers. It never touches MPS, MLX, live
   modules, random streams, the cursor or a pending write queue. If the worker
   is busy, coalesce requests for the next snapshot.
3. At the existing publication point check every version. Publish a complete
   result only if it covers precisely the required writes. On a mismatch,
   fault, cancellation or missed deadline, use the normal synchronous path.
   Drop outstanding proposals on rollback, reload, resize or compaction.
   Never wait for a stale result or read an earlier version to meet a deadline.
4. Keep weight updates, reservations, credit, MTM publication and ordered
   LTM writes on the owner. The next brick sees their committed values.
   [Sleep](../../bin/Sleep.py) requires a closed sentence and can change
   training mode, rehearse and forget. Do not run it on a live model from a
   worker. A safe consolidation experiment would build reverse-reference
   lists from committed relation IDs. At Sleep, revalidate the graph and live
   roots before using them. Decay, selection, forgetting and compaction remain
   at Sleep, exactly once.

The [CPU probe](../../test/bench_brick_overlap.py) snapshots recent signed
claims by value and packs the truth view. Three local CPU trials, each the
median of 30 rotated timings after warmup, gave these medians in microseconds.

| Occupied rows | Copied claims | Existing sync | Packed inline | Packed worker with immediate join |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 20 | 34 | 45 |
| 256 | 192 | 2572 | 56 | 69 |
| 2048 | 1024 | 14257 | 158 | 193 |

The packed paths include snapshot, source names, signed trusts and copying
the result tensor. They omit live publication and accelerator transfer.
Clearing the original inputs after capture left all results exact. The large
snapshot occupied 503,808 bytes. Batch the work before considering threads.
For small or unchanged stores, avoid a job entirely. This is a derived view,
not the complete consolidation algorithm.

## Sharing across lanes

[The sparse window](../../bin/SparseGraph.py) already prepares weights and
principal slots for a weight version. Preserve that reuse. A shared weight
matrix alone does not imply a shared address map or the same activity.

* When a seat vector is structurally broadcast across lanes, gather the slot
  map once and broadcast the indices. Keep per-lane writes and both evidence
  poles. Use the existing general path for a materialized or permuted map.
  Do not compare device tensors in Python to detect this case.
* For sentence close, form one mask of completed lanes excluding hard EOS.
  Apply `STMChunks.soft_reset_rows` and `ClauseScope.reset` once for that mask.
  Preserve per-lane callbacks, history, held references and hard document
  resets. Verify no intervening observer consumes partially cleared state.
  The microbenchmark covers tensor clearing only.
* Preserve independent STM trees, perception, MTM chains, RNG consumption,
  optimizer samples and credit. Never merge observations across lanes.
  The paired runs used 45,799 of 51,840 lane-rounds (88.35%). Idle lane-rounds
  are not a guaranteed speedup. Reordering sentences can change learning.

Three fresh trials per device gave the following median times in microseconds.
The MPS probes synchronize at each timing boundary. All checked tensors agreed
exactly, including untouched lanes. A permuted lane exercises the general path.

| Isolated operation | CPU serial | CPU shared | MPS serial | MPS shared |
| --- | ---: | ---: | ---: | ---: |
| Principal routing, 48 lanes × 1024 slots | 508.3 | 386.0 | 201.50 | 197.06 |
| Soft reset, 32 of 48 lanes, width 128 | 6047.7 | 191.4 | 8084.98 | 383.40 |

## Where to start at the brick boundary

A separate three-brick MPS run profiled the gaps before bricks 1 and 2.
Times are inclusive milliseconds under Python profiling. Child rows overlap
parent rows and instrumentation adds overhead. Use these to rank work only.

| Call | Gap 1 | Gap 2 |
| --- | ---: | ---: |
| Whole profile | 735 | 1090 |
| Reset | 697 | 1045 |
| dispatch_per_row_reset | 575 | 938 |
| _commit_autobind_from_stash | 392 | 679 |
| _autobind_property_concepts | 386 | 668 |
| lookup_word | 206 | 365 |
| dispatch_sentence_soft_reset | 141 | 134 |
| _detach_persistent_state | 10.54 | 10.39 |
| sync_from_ltm | 0.28 | 0.28 |
| flush_pending_writes | 0.17 | 0.17 |

1. **Prepare sensory form data once per immutable stash.** The per-row reset
   path in [Models](../../bin/Models.py) reaches a batch-wide scan in
   [Spaces](../../bin/Spaces.py). Of 16 and 28 stash calls, 4 and 7 ran the
   full scan, issuing 7,176 and 12,670 word lookups. These counts measure
   passes, not distinct documents. This is sensory form learning, separate
   from grammatical bind. Trace stash generation, requesting lane, ordered
   form observations, address allocations and resulting updates first.
   Reuse only pure grouping, span decoding and form-key preparation. Key the
   result by PID and seed grid versions, word grouping, spans, vocabulary,
   tiling and layout. If an immutable host copy already exists early enough,
   try preparing it during the scan under the worker contract above. Otherwise
   do it inline once. Replay every required lookup and observation in original
   order on the owner. Repeated observations may teach the model.
2. **Batch soft resets** after proving the callback ordering condition above.
   Test mixed EOS, repeated lanes, all hard, all soft and empty masks. Split
   at any intervening read. Measure full reset time including callbacks.
3. **Defer shared seat routing and background consolidation** until a profile
   shows material cost. Truth synchronization was cheap in these gaps.
   Measure again with a populated store before choosing a worker.

## Decision test

Compare each change separately with profiling off. Run paired trials in both
orders on a quiet host with fresh draws per pair, matched member streams and
identical frozen weights at entry. Check ordered callbacks and writes, slot
addresses, STM state, learning samples, weights, RNG and outputs at every
boundary. Force a stale proposal and a failed worker to verify fallback.
Record snapshot bytes, worker CPU, wait time, gap distribution, accelerator
memory, warm rebuilds and both throughput measures. Require exact state and
repeatable elapsed gains with zero warm rebuilds and passing age and speed
gates before changing defaults. A worker must also beat the batched inline
implementation. Keep the existing path if these conditions fail.
