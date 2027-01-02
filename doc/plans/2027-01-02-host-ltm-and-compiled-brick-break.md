# Host LTM and a compiled brick break

**Status:** Proposed. Nothing is built.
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

**Goals**

1. At most 0.1 s of CPU work between bricks, at 16 and at 48 lanes.
2. LTM in CPU memory, searched there. The GPU holds MTM only.
3. One compiled GPU step at the break, one upload and one readback.

**Not goals:** faster rounds inside a brick; the cognition-graph credit
defects (they need their own change); training on several GPUs (section 8 only
keeps the way open).

**What would make this a failure:** results that depend on how fast the CPU
happened to be; ideas lost or duplicated between the stores; time moved from
the break into the brick and counted as a gain.

## 2. What happens today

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
| **C** | **LTM on the CPU, misses answered in a later brick** | **The GPU never waits for a search. A miss is answered late** |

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
break N -> N+1   readback: new ideas, cues, counts
brick N+1        GPU runs. CPU: add N's ideas to LTM, then search N's cues
break N+1 -> N+2 upload: the rows found
brick N+2        recall finds them in MTM
```

**The answer arrives at a fixed brick, never "when ready".** If the search is
late, the break waits for it and reports the wait. Otherwise results would
depend on CPU speed.

**Search cost**, measured on the CPU at full capacity (16,384 rows x 1,052
values, random data, best 32 of each):

| Cues | 1 thread | 4 threads |
| ---: | ---: | ---: |
| 64 | 5.9 ms | 4.5 ms |
| 256 | 16.7 ms | 11.3 ms |

This is the product and selection only. It excludes order, place and parent
rules, and gathering the rows. Uploading 2,048 vectors of that width (8.2 MB)
took 0.9 ms on Metal.

## 6. Stores

- **LTM** is a CPU store. It alone holds the complete record. A worker thread
  owns all reads and writes between breaks.
- **MTM** is a fixed-size set of GPU buffers. Ideas written in a brick go there
  first. Each row has its durable name, a valid bit, a pinned bit and a
  written-this-brick bit.
- **Names** are issued on the GPU from the present counter, so a row has one
  name in both stores and the CPU never renames it.
- **Order of work in the worker:** add brick N's ideas, apply weight and trust
  changes, then search. A cue can therefore find an idea from its own brick.
- **Eviction** is chosen on the GPU and happens only after the row's latest
  values have been read back. An unsaved row cannot be evicted.
- **The relation table** stays on the GPU. It belongs to the concept allocator
  and rounds read it.
- **A rejected brick** publishes no ideas, requests or weights, as now.
- **Checkpoints and sleep** first wait for the worker to finish. A checkpoint
  also saves pending requests and answers, so a resumed run matches an
  uninterrupted one.

On Apple hardware the CPU and GPU share memory, so this frees little memory
there. The gain is that Python and the GPU stop waiting for each other. On a
separate GPU it also frees the 70 MB and removes the capacity limit.

## 7. The break

One compiled GPU step does the following:

| Work | Today (16 lanes, profiled) | Change |
| --- | ---: | --- |
| Reconstruction and answers | ~100 ms | Part of the compiled step. Only final text ids are read back |
| Admitting new word forms | ~90 ms | Counts and new rows in GPU tables. The CPU receives only newly admitted spellings |
| Resetting lanes | ~60 ms | One masked reset over all lanes |
| Listing relation rows | ~40 ms | A fixed-size mask; no list is read back |
| Committing weights | ~30 ms | Same step; still conditional on the brick's checks |

These times overlap and include profiler overhead. They rank the work. They are
not savings to add up.

**One readback** extends the existing `BreakPacket`: checks, counts, new ideas,
cues, newly admitted spellings and final text ids.
**One upload:** the next text, the LTM rows found, and their MTM seats.

All shapes are fixed, so a new number of words or rows does not recompile. If a
fixed buffer fills, the remainder waits for the next break and is counted. It is
never dropped silently. Requests are the one exception (section 4).

**CPU budget**

| CPU work | Budget |
| --- | ---: |
| Decode the readback and check it | 20 ms |
| Prepare the next text | 30 ms |
| Pack the LTM rows found | 10 ms |
| Launch GPU work | 20 ms |
| Reserve | 20 ms |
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
3. **Host LTM,** R4 to R6, and the worker.
4. **Compiled break,** one row of section 7 at a time, largest first.
5. **Enforce the limit** in the speed gate: 0.1 s at 16 and 48 lanes.

**Tests that matter**

- A cue repeated in one lane returns the same row each time.
- A row only in LTM is pulled at the stated break, then returned to every lane.
- It is still there in the first brick that can use it, with MTM full.
- Slowing the worker changes no result, only the reported wait.
- A rejected brick leaves LTM, MTM and the requests as they were.
- Save, resume and continue equals an uninterrupted run.
- No transfers between bricks beyond the one upload and one readback.

Tests that set a small MTM are essential. At the sizes above nothing can miss
until LTM passes 2,048 rows, so short runs would pass without using this path.

**Existing text and tests to change in stage 2:**
`test/test_stm_remember_recall.py` expects the second recall to skip pulled
rows. `doc/ModelLoop.md`, `doc/OperatorCatalogue.md` and `doc/QueryContracts.md`
describe recall as a match against nonresident LTM rows.

## 10. Open ruling

**When is an answer available?** Section 5 searches during brick N+1, so a
question from brick N is answered in **N+2**. At today's LTM size the search is
short enough to run inside the break, which would answer in **N+1** and remove
the overlap between worker and brick. It would use roughly 6 to 17 ms of the
100 ms limit, and more as LTM grows.

Recommendation: answer in N+1 now, and keep the worker's interface so the search
can move to N+2 when it passes 20 ms. That move is a setting, never automatic,
because it changes results.
