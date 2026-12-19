# Per-Lane 1-Active-Sentence Ring and No-Refill Brick Drain (Option 1)

Status: **Planned — Item 1.0** (target: Codex, to be included in the final Item
1.0 round after Codex's current branch lands on `main`). Builds on
[Continuous GPU Execution](./2026-12-18-continuous-gpu-execution.md) and
[`ContinuousBrick.py`](../../bin/ContinuousBrick.py).

## Goal

Eliminate ragged-sentence waste, lane rewinds, blocked `S > 1` input prefetch,
and concatenated multi-sentence bank padding by feeding **one active sentence
per lane** from a bounded per-lane device ring, turning over each lane
independently inside the loop, and ending each brick with a **no-refill drain**
of the single in-flight sentence per lane.

## Measured Baseline (`c8d8376ec9`, `B=16 S=4`, MPS `bf16` Inductor)

From the [integrated MPS `bf16` verification](../Testing.md#integrated-post-integration-tier1--continuous-gpu-execution-mps-bf16-verification-2026-12-18):

- `packed = 64` sentences (`4 × 16`), `completed = 53` → **`11` sentences
  (`17.2%`) truncated and rewound** by `ds.rewind_stream_brick` on every brick.
- `scheduled = 171` rounds, `lane_rounds = [120..156]` (mean `145.25`) →
  **`15.1%` idle lane-rounds** waiting on the slowest lane.
- Concatenating `S=4` sentences into one sensory bank forces **`W = 47`
  occurrences** on every round even though each lane reads one ~5-word sentence
  at a time, inflating `read_bank`, `FieldPi`, `count_window`, and `imagine`.
- Because `ds.rewind_stream_brick` depends on `completed` after `runBatch`,
  [`InputWorkers.py`](../../bin/InputWorkers.py) cannot pre-encode brick `k+1`
  during brick `k` for `S > 1` (`bin/Models.py:17557`).

## Architecture — Option 1

### 1. Per-lane FIFO ring (`ContinuousBrick.Ring`)

- Maintain a bounded per-lane device ring of `Q` queued sentences per lane
  (`Q = 2..4`, monotonic per-lane `written` / `read` sequence numbers).
- [`InputWorkers.py`](../../bin/InputWorkers.py) encodes sentences
  asynchronously and stages them via `offer(...)` with backpressure when a lane
  ring is full; never overwrite unread slots.
- A starved lane pauses cleanly with its valid mask cleared — **zero synthetic
  commands** on starved lanes.
- Bytes, occurrence boundaries, and `document_end` flags stay resident on
  device.

### 2. One active sentence per lane in the sensory window

- Expose **only each lane's single active sentence** to the sensory bank and
  compose loop (`W ≈ 12..16` instead of `47`), cutting occurrence-scaled work in
  `read_bank`, `FieldPi`, `count_window`, and `Salience.imagine` by roughly
  `3×`.
- Keep fixed padded tensor shapes per compiled region (zero steady graph
  captures on Brick 1+) while tightening active-row bounds inside `FieldPi` and
  `imagine`.

### 3. Independent in-loop per-lane sentence turnover

When lane `b` emits `done` or exhausts its per-sentence `attention_budget`
during the brick:

1. **Finalize credit for lane `b` only** under the brick's single weight
   version $\theta_k$: `ViterbiCredit` Bellman backup, `act()`/`look()` error,
   `bind()`/`remember()` credit, and `LocalLearningSession` receipts.
2. **Reset intra-sentence state for lane `b` only**: `STMChunks`,
   `ComposeRounds` tape, `LookHistory`, `Proprioception`, and `Articulation`.
3. **Preserve or reset document state for lane `b`**: reset lane `b`'s `MTM`
   / document context **if and only if** `document_end` is set on the finished
   sentence.
4. **Pop lane `b`'s next queued sentence** from its ring (when refilling is
   open) and resume lane `b` on the very next round while sibling lanes continue
   uninterrupted.

### 4. Brick boundary: target round budget `R` + no-refill drain

- During rounds `0 .. R-1` (sized for ~4–8 sentences/lane), lanes that close a
  sentence pop their next queued sentence and keep running.
- At round `R`, **close refill** and let only the single in-flight sentence per
  lane finish (`~5–15` rounds, `< 5%` drain tail vs `15.1%` stacked tail today).
- Commit all completed receipts in one `BreakPacket` /
  `LocalLearningSession.commit()` step under $\theta_k$, preserving per-stream
  transaction checks and the shared weight-update barrier.

### 5. Why sentences do NOT cross the brick boundary in Item 1.0

- Keeps every sentence's Bellman backup, inverse-chain credit, `bind()`
  credit, and `BreakPacket` rollback strictly inside **one weight version
  $\theta_k$**.
- Avoids serializing/carrying open `STMChunks` trees, `ComposeRounds` tapes,
  `LookHistory`, `Proprioception`, `Articulation`, and partial
  `LocalLearningSession` receipts across bricks.
- Cross-brick in-flight carry remains an optional post-1.0 optimization only if
  profiling after Option 1 shows the 1-sentence drain tail is still material.

### 6. Monotonic cursor, async prefetch, and exact mid-epoch resume

- Replace `ds.rewind_stream_brick` (`bin/Models.py:17742`) with monotonic
  per-lane pull into the ring.
- Call `Corpus.admit_stage` when sentences are enqueued (not only at brick
  start), and record per-lane committed sentence counts in checkpoints so
  mid-epoch resume restarts cleanly from exact lane positions (lifting the
  `use_stream_bricks and resume_skip` restriction at `bin/Models.py:17549`).

## Expected Touched Files

- `bin/ContinuousBrick.py` — per-lane active slot + refill-open flag + drain
  termination predicate.
- `bin/InputWorkers.py` — continuous monotonic per-lane ring fill for `S > 1`.
- `bin/Models.py` — replace concatenated `use_stream_bricks` +
  `rewind_stream_brick` loop with ring-fed 1-active-sentence brick runner and
  per-lane checkpoint cursor.
- `bin/SentenceAttends.py` — masked per-lane sentence close, credit finalize,
  state reset, and next-sentence pop inside the compose loop.
- `bin/StreamBrick.py` (or retire concatenated-brick rewind helpers once
  superseded).

## Verification & Acceptance Gates

### CPU Tests (seed-free, no `skip`/`xfail`)

1. **Zero-rewind parity:** unequal lane sentence lengths through a 2-brick ring
   run match sequential per-sentence execution in consumed bytes, emitted
   strokes, memory state, and learned parameters — with `rewound == 0`.
2. **Document-end isolation:** a `document_end` flag on one lane resets only
   that lane's `MTM` and never leaks into sibling lanes.
3. **Starved lane & backpressure:** empty lane ring pauses that lane without
   synthetic commands; full ring applies backpressure without overwriting unread
   slots; wraparound preserves sequence order.
4. **No-refill drain:** once refill closes at round `R`, no new sentence starts
   and every in-flight sentence completes its credit under $\theta_k$.
5. **Fault injection:** invalidating a brick prevents dependent work from
   consuming rejected state and retains diagnostics in `BreakPacket`.
6. **Mid-epoch restart:** checkpointing after brick `k` and resuming reproduces
   the exact next sentence per lane.

### ArborStudio `MPS bf16` Gates (Strictly Sequential)

- ATen census + solve audit (`B=8 S=1`, `B=16 S=4`, Inductor `max-autotune`,
  `--sparse-graph --no-branch-on-choice --no-backprop --sigma-pi-cost-critic`):
  `0/0/0` producer reads/decomps, `0` Jacobi post-init, `0` steady graphs on
  Brick 1+, driver `< 10.66 GiB`.
- `bench_tree_pump.py`: `rewound == 0`, active window `W` shrunk to 1-sentence
  width, drain tail `< 5%`, `InputWorkers` prefetch active during `S > 1`, and
  Item 1.0 throughput target `>= 10 sent/s` (`<= 5.3s` per 53-sentence equiv).
- `3×` fresh `age_gate` (`AGE_GATE_ARGS="--no-backprop --sigma-pi-cost-critic"`):
  reload `age 1.00`, `one word 8/8`, `recognise a form 8/8`, `echo 19/19`,
  `Felix >= 10/11`, wall `<= 109s`.
- Standing rules: `torch.autocast(..., enabled=False)` around fp32/fp64
  local-learning matmuls, zero new `nn.Linear` on active paths, zero new
  `_concept_row_of(` outside `CONCEPTUAL`, `test_doc_links.py` and
  `test_document_covers.py` green.
