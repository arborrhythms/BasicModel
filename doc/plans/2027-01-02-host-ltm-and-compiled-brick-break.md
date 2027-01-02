# Host LTM and a compiled brick break

**Status** — Stages 1–3 implemented from `b40151afc3`. See the
[measurements and remaining gates](../Testing.md#host-ltm-and-resident-recall).
Stage 4 has compiled device routines and a shared packet. The complete scan
gap still has extra transfers. Stage 5 reports elapsed and CPU time with
100 ms as a reference. It adds no rejection criterion.
**Date:** 2027-01-02
**Base:** `51f4022d6b`

## 1. Intent

Alec, 2027-01-02:

- "we should only spend about 0.1 second on CPU in between bricks, at most."
- "Weights should stay on GPU and be updated there."
- "since LTM queries happen on CPU, only MTM buffers need to be updated."
- "we want to move things to GPU that can run there, so that performance
  increases with GPU speed and number of processors."
- On a recall that misses MTM: it waits a brick, and the row "should be pulled
  from LTM into MTM, so that any further recalls() when it is in MTM will
  receive it."
- On when an answer arrives: the next brick, with the search inside the break.

**Goals**

1. Reduce CPU work between bricks at 16 and 48 lanes. Use 0.1 s as a
   rough reference when comparing runs.
2. LTM in CPU memory, searched there. The GPU holds MTM only.
3. Compiled GPU work at the break, with one readback and one upload.

**Not goals:** faster rounds inside a brick; the cognition-graph credit
defects (they need their own change); training on several GPUs (section 8 only
keeps the way open).

**What would make this a failure:** results that depend on how fast the CPU
happened to be; ideas lost or duplicated between the stores; time moved from
the break into the brick and counted as a gain.

## 2. Baseline before Stage 1

Measured on Metal, eager mode, `--attention-budget 16 --sentences-per-brick 2`,
from the end of one brick's credit to the start of the next brick's. Means of
four gaps (16 lanes) and three gaps (48 lanes). A little benchmark reporting
is included.

| | 16 lanes | 48 lanes |
| --- | ---: | ---: |
| Time between bricks | 0.69 s | 1.10 s |
| CPU time of the main thread | 0.31 s | 0.46 s |

- **Weights** are all on the GPU (434 parameters). No read of a weight back to
  the CPU was seen in the gap.
- **LTM** is on the GPU: capacity 16,384 rows, 70 MB of columns, in the
  benchmark's configuration. MTM holds up to 4,096 of its rows
  (`residentIdeas`). The base `data/model.xml` sets `ltmCapacity` to 1,024, so
  there MTM always holds all of LTM. `IdeaCache._select` keeps all of LTM
  resident until LTM passes half of MTM, 2,048 rows
  (`bin/MemoryCache.py`). Below that size no recall can miss.
- **Row names** are also kept in Python lists and dictionaries, and
  `stage_recall` loops over every LTM row at each opening where it runs.
- **Recall searches all of LTM inside the brick.** `stage_recall` builds its
  bank from every LTM row.
- **A repeated recall does not return the same row.** `memory_candidates`
  (`bin/Memory.py`) hides the rows the lane has already pulled. Called three
  times with a cue equal to row 2 of six, it returned rows 2, 3 and 0.
- **Recall has no miss threshold.** It returns the best remaining row,
  however poor the match.

## 3. Approaches

| | Approach | Trade-off |
| --- | --- | --- |
| A | Keep LTM on the GPU and compile its maintenance | No delayed answers. LTM stays limited by GPU memory and is copied to every GPU |
| B | LTM on the CPU, searched during the brick | No delayed answers, but every miss stalls the GPU |
| **C** | **LTM on the CPU, misses answered in the next brick** | **No stall inside a brick. A miss is answered one brick late, and the search counts against the 0.1 s** |

Alec chose C.

## 4. Recall

**R1. Recall searches MTM only.** It returns the best match among all valid
MTM rows, in the same tick, on the GPU.

**R2. A row in MTM can be recalled again.** The mask that hides rows a lane has
already pulled is removed. `recall_cost` already charges a memory's transfer
once per lane, and each recall still pays its effort, so repeating a recall
earns nothing extra.

**R3. Every recall also asks LTM, unless MTM holds all of LTM.** The cue goes
into a fixed GPU request buffer. This needs no miss threshold: a miss is simply
a search that finds a better row than MTM had. `recall_intension` already
records requests this way.

**R4. What LTM finds is pulled into MTM.** The best match always enters, with
the ideas it is made of. Further matches, up to the present 32 per request
(`GATHERED`), enter as room allows. From then on R1 finds them, for every lane.

**R5. A pulled row is not evicted before it can be used.** It is pinned through
the first brick in which it is available. After that it competes as other rows
do. Recall marks when a row was last recalled, for eviction only; it still does
not change `weight`.

**R6. The answer goes to MTM, not to the lane that asked.** That lane's sentence
has usually closed. The asking recall returns MTM's best row, or nothing if MTM
is empty.

Consequence of R3 and R6: while a better row is on its way, a recall can return
a weaker one. Consequence for credit: the asking recall is not rewarded for a
row that arrives later. The later recall that uses the row is.

**Requests are bounded.** The present limit of 64 per brick (`REQUESTS`) stays.
Equal cues are merged first. If more remain, the newest are kept, as today, and
the number dropped is reported.

## 5. Timing

```text
brick N          rounds write cues to the request buffer
break N -> N+1   1. GPU: finish the brick (answers, new word forms)
                 2. readback: new ideas, cues, counts, final text ids
                 3. CPU: add N's ideas to LTM, then search N's cues
                    GPU, meanwhile: reset lanes, commit weights
                 4. upload: the rows found and the next text
brick N+1        recall finds them in MTM
```

**A question from brick N is always answered in N+1.** The break waits for the
search, so results never depend on CPU speed.

**Search cost**, measured on the CPU at full capacity (16,384 rows x 1,052
values, random data, best 32 of each):

| Cues | 1 thread | 4 threads |
| ---: | ---: | ---: |
| 64 | 5.9 ms | 4.5 ms |
| 256 | 16.7 ms | 11.3 ms |

This is the product and selection only. It excludes order, place and parent
rules, and gathering the rows. Uploading 2,048 vectors of that width (8.2 MB)
took 0.9 ms on Metal.

**If LTM grows.** Search time rises with the number of rows. Should it pass
20 ms, the search could instead run during brick N+1 and answer in N+2. That
would change results, so it would be a setting chosen by a person, never an
automatic switch. It is not built now.

## 6. Stores

- **LTM** is a CPU store. It alone holds the complete record. It is read and
  written only inside the break, so it needs no worker thread or locks.
- **MTM** is a fixed-size set of GPU buffers. Ideas written in a brick go there
  first. Each row has its durable name, a valid bit, a pinned bit and a
  written-this-brick bit.
- **Names** are issued on the GPU from the present counter, so a row has one
  name in both stores and the CPU never renames it.
- **Order of work in the break:** add brick N's ideas, apply weight and trust
  changes, then search. A cue can therefore find an idea from its own brick.
- **Eviction** is chosen on the GPU and happens only after the row's latest
  values have been read back. An unsaved row cannot be evicted.
- **The relation table** stays on the GPU. It belongs to the concept allocator
  and rounds read it.
- **A rejected brick** publishes no ideas, requests or weights, as now.
- **Checkpoints and sleep** run after the break has finished. By then every
  request has been answered, so there are none to save. Anything held over from
  a full buffer (section 7) is saved.

On Apple hardware the CPU and GPU share memory, so this frees little memory
there. The gain is that Python and the GPU stop waiting for each other. On a
separate GPU it also frees the 70 MB and removes the capacity limit.

## 7. The break

Two compiled GPU steps, one on each side of the readback (section 5), do the
following:

| Work | Today (16 lanes, profiled) | Change |
| --- | ---: | --- |
| Reconstruction and answers | ~100 ms | Part of the first step. Only final text ids are read back |
| Admitting new word forms | ~90 ms | Counts and new rows in GPU tables. The CPU receives only newly admitted spellings |
| Resetting lanes | ~60 ms | One masked reset over all lanes |
| Listing relation rows | ~40 ms | A fixed-size mask; no list is read back |
| Committing weights | ~30 ms | Part of the second step; still conditional on the brick's checks |

These times overlap and include profiler overhead. They rank the work. They are
not savings to add up.

**One readback** extends the existing `BreakPacket`: checks, counts, new ideas,
cues, newly admitted spellings and final text ids.
**One upload:** the next text and the LTM rows found. The GPU chooses their MTM
seats.

All shapes are fixed, so a new number of words or rows does not recompile. If a
fixed buffer fills, the remainder waits for the next break and is counted. It is
never dropped silently. Requests are the one exception (section 4). The upload
buffer always has room for the best match of each of the 64 requests, so those
never wait.

**CPU budget**

| CPU work | Budget |
| --- | ---: |
| Decode the readback and check it | 15 ms |
| Add new ideas to LTM and search it | 20 ms |
| Pack the LTM rows found | 10 ms |
| Prepare the next text | 25 ms |
| Launch GPU work | 15 ms |
| Reserve | 15 ms |
| **Total** | **100 ms** |

These are targets, not measurements. Stage 1 tests them.

## 8. Several GPUs, later

Lanes divide between GPUs and weights are copied to each, with updates combined
on the GPUs. One CPU LTM serves all of them. Each answer goes to every MTM at
the same break, so the copies agree. Nothing above may assume that one GPU holds
all lanes.

## 9. Stages

Each stage lands alone, with tests that fail first.

1. **Meter.** Report CPU time between bricks, time the break waits, and the
   number and size of transfers. No behaviour change.
2. **Recall rules** R1 to R3, with LTM still on the GPU. This changes learning,
   so the age gate runs here, apart from the speed work.
3. **Host LTM,** R4 to R6, searched inside the break.
4. **Compiled break,** one row of section 7 at a time, largest first.
5. **Report timing** at 16 and 48 lanes. The 0.1 s estimate is advisory.

**Tests that matter**

- A cue repeated in one lane returns the same row each time.
- A row only in LTM is pulled at the stated break, then returned to every lane.
- It is still there in the first brick that can use it, with MTM full.
- Slowing the search changes no result, only the reported break time.
- A rejected brick leaves LTM, MTM and the requests as they were.
- Save, resume and continue equals an uninterrupted run.
- No transfers between bricks beyond the one upload and one readback.

Tests that set a small MTM are essential. At the sizes above nothing can miss
until LTM passes 2,048 rows, so short runs would pass without using this path.

### Implementation notes for Stages 1–3

Use `--timing-debug` on the native benchmark for both gap measurements. The
transfer meter counts logical main-thread Torch copies and scalar reads. A
shared DLPack view is not a copy. These counts do not measure Metal bus traffic.

`stage_recall` snapshots occupied MTM rows at opening. The scan carries
64 cue vectors, validity bits and an overflow count only when some ideas
are absent. Equal cues retain their newest position, with lane order breaking
ties. The separate automatic one-back archive tracks completed events. Its
event consumption rule does not exclude a shared row from repeated recall.

At acceptance the cache saves rows under their existing names, then settles
priming and searches on CPU. Device ranking uses last recall, activity plus
weight, and row order. The host resolves constituent names and live references.
The normal half-cache write reserve is available for best answers. If even
the physical cache cannot fit all best answers, the remaining names wait in
order for the next break. Extra candidates are opportunistic. Admission
metadata in the checkpoint joins by durable name after compaction. Rejection
restores the accepted resident set and discards pending cues. Names allocated
to abandoned writes remain retired to avoid aliasing stale references.

`test/test_host_ltm.py` exercises the break with a six-row MTM and a 32-row
LTM, including full capacity, timing independence, checkpoint continuation,
rejection and a separate real operator walk.

### Implementation notes for Stage 4

`BrickBreak` uses scripted Torch tensor operations on the existing device.
The two sides of the barrier consist of several compiled routines. On the
first side, reconstruction selects the winning bytes and preserves tie order.
A stable sort counts exact spellings. Already promoted words keep their
counts on device until acceptance. The host still needs first sightings to
allocate temporary words and track their promotion across bricks.

`BreakPacket` aligns mixed tensor columns to eight bytes and copies them with
the checks. The packet can also carry final text ids produced after the
proposal is sealed. Reading those ids does not publish the proposal.
Rejection discards the reports and queued weights. An accepted packet supplies
the host cache with the values it captured. Columns written later need a
second copy to preserve the final state.

On the other side, the device publishes validated weights. The host sends
the selected resident columns and pin mask together. Relation lookup uses
a fixed mask that excludes transitions. A single lane mask combines repeated
soft clears of the shared sentence tree. Hard clears retain their own
document semantics.

The end-to-end one-readback and one-upload goal remains open. The packet test
counts packet reads only. Opening the next input, host spelling and relation
bookkeeping, late answer checks and diagnostics still cross the device
boundary separately. See the [measured gaps](../Testing.md#compiled-brick-break).
TorchScript is deprecated in the installed Torch version. These routines
retain ATen semantics and do not fuse the entire break into two MLX launches.

### Timing report

With `--timing-debug`, the native benchmark prints a `BREAK` record containing
the mean over consecutive brick pairs. `between_batches` measures the short
interval from the end of one batch to the start of the next. `between_scans`
also includes closing the previous brick and opening, recording and binding
the next. Compare `between_scans_cpu_ms` with the 100 ms reference.
The original speed, graph and rebuild gates still apply.

## 10. Rulings

All by Alec, 2027-01-02.

1. LTM is searched on the CPU, and a recall that misses waits a brick.
2. The row found is pulled into MTM, where later recalls receive it.
3. The answer arrives in the next brick, N+1, with the search inside the break.

## 11. Scaling & Continuous-Stream Addenda (2027-01-02)

Six follow-up rulings for Stage 4–5 (after Codex returns with Stages 1–3):

1. **Measure GPU busy % first.** Sweep `B ∈ {16, 32, 48, 64, 96}` on the native
   path (`mlx-native`, `bf16`) and record `words/s`, `ms/tick`, `mlx_peak_mib`,
   and GPU active % before further optimization. If GPU is idle, fix CPU/sync
   bottlenecks first; if full, shrink work per lane.
2. **Eliminate per-lane CPU/GPU sync loops.** Replace per-tensor
   `bool(torch.isfinite(value).all())` inside `WhatInteractionMemory._detach_what_value`
   (`bin/Layers.py`, called per lane in `bin/Thoughts.py`) with a single batched
   device-side `isfinite` reduction per brick in `BreakPacket`. Vectorize
   `_answer_batch` (`bin/Models.py`) so nothing on the CPU loops over lanes.
3. **Keep bricks 100% full with partial-sentence carry.** Report
   `active_lane_pct` in the meter. Make each brick a fixed `T` ticks over
   continuous per-lane streams: when lane `b` finishes a sentence on tick `t < T`,
   record its receipt, masked-reset only lane `b`'s sentence-local state, advance
   `byte_pos[b]`, and start the next sentence immediately. At tick `T`, carry
   in-flight fixed-shape state (`byte_pos[B]`, `CompactSTM.Forest`, unit-delay
   buffers, `DelayEligibilityTrace.z`, and partial `OnlineCredit` segment) into
   brick `N+1`. Keep an explicit sentence-aligned mode for frozen `Assessment`
   exams.
4. **Eliminate CPU text prep.** Stream raw UTF-8 bytes (`uint8[B, CHUNK]`)
   directly from mmap/disk to GPU. Parse word/delimiter/sentence boundaries on
   device via `byte_pos[B]`, and count word forms in a fixed-size open-addressed
   GPU hash table (`uint64` 64-bit FNV-1a/xxHash keys + `int32` counts), returning
   only newly promoted raw byte slices in `BreakPacket`.
5. **Scale the LTM request limit.** Replace the fixed `REQUESTS = 64` cap
   (`bin/MemoryCache.py`) with a lane-scaled buffer (e.g., `max(64, 2 * B)`),
   keeping shapes fixed per `B` so MLX never recompiles.
6. **Multi-GPU collision & sync rules.** Shard lanes across `G` GPUs with
   replicated weights and one CPU LTM. GPU `r` allocates durable row names via
   `next_name = r + k * G` (or disjoint per-brick blocks), raw 64-bit UTF-8 form
   hashes are globally identical across GPUs without coordination, weight deltas
   are reduced once per brick, and LTM answers broadcast to every GPU's MTM at
   the same break.
