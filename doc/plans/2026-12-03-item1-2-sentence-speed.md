# Twenty sentences a second (item 1.2)

The goal is training at 20 sentences per second on the Apple M4 Max (32-core GPU, 36 GiB).
On the actual `data/BasicModel.xml` + `math_chain` target (`B=8`, MPS), Fix #1 currently runs
at **0.282 sentences/s** eager and **0.249 sentences/s** with `MODEL_COMPILE=inductor` across
8 compiled sub-regions (see [the benchmark log](../benchmarks/2026-12-03-sentence-speed-baseline.md)).
The arithmetic is not what limits it: the work per word is about that of a depth-4 NanoChat,
roughly 40M parameters touched ([FutureWork](../FutureWork.md#throughput-levers-for-the-serial-loop)),
and ~90% of brick wall time goes to CPU-side Python orchestration and GPU→CPU host reads
(which stall Metal until the GPU finishes). Default test and training target: `B=8` with
`MODEL_COMPILE=inductor` on `ArborStudio.local`, `data/BasicModel.xml`.

## 1. What the code does today (updated 2026-12-04 after `77dfa7626c`)

**Landed 1.2 structural foundation (`3f816b5243` + `77dfa7626c`).** Earlier commits already landed:
- **One sentence per row & once-per-brick optimizer step:** `packSentences`, the inner
  `for sid` sentence loop, `SentenceCompose.saved_sentence_values`, and the
  thought-logits `saved_tensors_hooks` are removed; `ConceptualField.detached()` replaces
  zeroing clones.
- **Unified occurrence width & dynamic brick width:** `BasicModel.xml` and `data/model.xml`
  declare `<occurrenceCapacity>256</occurrenceCapacity>` (replacing `serialWordCapacity`);
  bricks size dynamically to their longest active occurrence row (`W <= occurrenceCapacity`);
  image occurrences join `PerceptBank` (`bin/BasicPercepts.py`, `bin/ImagePercepts.py`).
- **Single look loop, `_closure_plan`, & `PerceptBank` partial moves:**
  `ConceptualSpace._bind_attended_concepts` (`bin/Spaces.py`) uses `_closure_plan` in
  eager runs too; `PerceptBank` moved from `BasicModel` to `PartSpace` (`bin/Spaces.py`);
  `Looks._run_compose_loop` is now the single look path (`Looks.step` removed in `77dfa7626c`)
  and `open_look` is shared.
- **Runtime batch calibration & Fix #1 (`B=8` unblocked):** `bin/BatchSizing.py` adds
  two-point runtime sizing with `estimate_auto_batch_size` fallback (`3b4c98e579`) and
  `<batchMemoryShare>0.5</batchMemoryShare>`; `GenerateOccupation.bank` bucketing,
  `Expectation.match_symbols` `cdist` chunking, and per-order active-row growth unblock `B=8`
  eager and Inductor within the 22.46 GiB MPS cap.

**What still blocks canonical GPU ownership, full-sentence compilation, and 20 sent/s:**
1. **Non-canonical containers & copies still in hot paths.** State has not yet been
   consolidated exclusively into the canonical owners (`STM`, `MTM`, `LTM`, `PerceptualSpace`,
   `ConceptualSpace`, `SymbolSpace` via `SubSpace` / `SubSpaceView`, and minimal `BasicModel`
   with defaults in `data/model.xml`). For example, `PartSpace` holds `PerceptBank` in a Python
   `dict` (`_sentence_banks`) via a monkey-patched attribute hook (`bin/Models.py`),
   `ConceptualMeaning` / `SentenceBoundary` rebuild metadata on the CPU, and remaining
   `Codebook.lookup_rows` callers still sit inside per-word/per-look execution.
2. **A sentence still does not compile as one graph.** Since `77dfa7626c` removed `Looks.step`,
   `Looks._run_compose_loop` runs all looks (`_read_round(..., scheduled=...)`), leaving the
   four look regions in `Models._enable_sentence_regions` (`narrow`,
   `look_interpret_and_spread`, `look_forecast_observe`, `occurrence_credit_observe`) unused
   until ported or absorbed into full-loop capture
   ([1.4→1.2 handoff §1](handoff/2026-12-04-item1-2-from-item1-4.md#1-the-compiled-sentence-regions-and-the-one-loop)).
   `PartSpace._embed_ladder_word_major` still consumes learned span endpoints on the host, and
   profiled runs still execute ~812–2,443 host reads/sentence (`.tolist()`, `.item()`,
   `bool()`, `int()`).
3. **Explore/exploit paths are still serialized.** `WholePaths.output_only` path-tiling was
   removed in `37168ea0dd`, and `BasicModel`'s main compose loop (`bin/Models.py`) still runs
   `explorePaths` sequentially with `WalkTrials.ThoughtTrialState` save/restore; a real
   `paths × streams` axis belongs inside `Looks._run_compose_loop`'s carried state
   ([1.4→1.2 handoff §2](handoff/2026-12-04-item1-2-from-item1-4.md#2-paths-one-process-and-where-a-path-axis-belongs)).
4. **Live `torch.linalg` solves outside `<naive>true</naive>`.** `MeaningKernels.py` still
   uses `torch.linalg.solve_ex` on masked verb inversion, and `Language.py`, `Layers.py`,
   `IndependentComponents.py`, `PositiveEvidence.py`, and `Spaces.py` retain live
   `torch.linalg` solve/inverse calls outside Sigma/Pi's `<naive>` debug mode.
5. **Post-expansion batch calibration & default discrepancy.** Brick-0 calibration runs before
   codebook expansion (`32768 -> 127082` rows), choosing `B=5` on 36 GiB M4 Max even though
   `B=4` OOMs on Brick 3 without Fix #1 (`Expectation.py` / `GradientProjection.py`). Meanwhile
   `data/model.xml` still sets `<batchSize>64</batchSize>` while `data/BasicModel.xml` sets
   `<batchSize>0</batchSize>` and `bin/Models.py` methods keep `batchSize=10` defaults.

## 2. Alec's rulings (2026-12-03 & 2026-12-04)

### 2026-12-03 rulings
- On scoring candidate paths as one batch: limit mid-sentence shared-structure mutations to
  sentence boundaries, then run explore/exploit paths in parallel sharing one input-percepts
  step on the GPU.
- On sentence compilation: compile the whole sentence on GPU without breaks.
- On percepts: look up percepts once and keep them in the perceptual space for the sentence.
- On hooks on saved tensors: eliminated by one sentence per row and once-per-brick optimizer
  steps (weights change slowly while STM, MTM, and LTM update between bricks).
- On Python in the traced reading loop: schedule its removal (`_closure_plan` in eager runs).
- On reconstruction: keep reconstruction running on every sentence.
- On columns: one column of a brick is one occurrence of any modality (word unit or pixel).
- On runtime batch size: determine batch size at runtime from memory footprint estimation.

### 2026-12-04 rulings
- **Canonical data structures before optimization:** refactor first so code reads and writes
  exclusively to GPU-resident preallocated tensors inside canonical owners (or their subfields)
  with zero data copies:
  - *Memories:* `STM`, `MTM`, `LTM`.
  - *Cognition:* percepts in `PerceptualSpace`, concepts in `ConceptualSpace`, and symbols in
    `SymbolSpace`, exposing codebooks **only** through a `SubSpace` wrapper (`SubSpace` /
    `SubSpaceView`).
  - *Model:* `BasicModel` reads the model file and holds minimal state; `data/model.xml` holds
    all defaults for derived model files.
- **Two-phase 1.2 order:** Step 1 is exclusive use of those canonical data structures; Step 2 is
  capturing a full compiled graph of a sentence without `.item()` or similar host-read/graph
  breaks.
- **No live `torch.linalg` solves:** `torch.linalg` solves (`solve`, `solve_ex`,
  `solve_triangular`, `pinv`, `lstsq`) cannot remain in live non-`naive` paths; `torch.linalg`
  lives only under Sigma/Pi's `<naive>true</naive>` debugging option (and offline small-block
  SVD unit-test references). Use Householder factorization (`W = Q_out D Q_inᵀ`) for the
  temporal verb map, reversing without solves via `Q_in D⁺ Q_outᵀ`.
- **Target & test discipline:** `B=8` with `MODEL_COMPILE=inductor` on `ArborStudio.local`
  (`data/BasicModel.xml`) is the main test/training target; run tests on `ArborStudio.local`
  and run performance tests only when requested or when diagnosing what to optimize.

## 3. The steps

0. **Measure first (ongoing per step).** Record throughput, Python/Torch call counts, host
   reads (`.tolist()`, `.item()`, `bool()`, `int()`), graph breaks (`TORCH_LOGS=graph_breaks`),
   and peak MPS allocated/driver memory in
   [the benchmark log](../benchmarks/2026-12-03-sentence-speed-baseline.md) on `data/BasicModel.xml`
   + `math_chain` (`B=8`, `MODEL_COMPILE=inductor` on `ArborStudio.local`).

1. **Canonical GPU-resident data structures only, zero data copies.**
   Refactor live paths so they use exclusively canonical owners (`STM`, `MTM`, `LTM`,
   `PerceptualSpace`, `ConceptualSpace`, `SymbolSpace`, `BasicModel`) or their subfields:
   - Keep all tensors GPU-resident and preallocated; eliminate host/device and intra-pass data
     copies, dynamic Python container churn (`ConceptualMeaning` / `SentenceBoundary` host
     metadata), and monkey-patched cross-space hooks.
   - Route all codebook access strictly through `SubSpace` / `SubSpaceView` wrappers backed by
     the owning space's preallocated buffers (`PerceptBank` held as Space-owned tensors rather
     than `PartSpace._sentence_banks` dict; every live `lookup_rows` call inside a sentence reads
     from that Space-owned bank).
   - Keep `BasicModel` minimal and move all remaining defaults for derived model files (such as
     `data/BasicModel.xml`) cleanly into `data/model.xml` / `data/model.xsd` (reconciling
     `<batchSize>` defaults).
   Done when the ownership audit and hot-path trace show exclusive canonical GPU-resident
   storage with zero unapproved copies or cross-space attribute writes.

2. **A whole sentence compiled on GPU, without breaks.**
   - Eliminate every host read inside a sentence (`.item()`, `.tolist()`, `bool()`, `int()`,
     including learned span endpoints in `PartSpace._embed_ladder_word_major` and any remaining
     `_closure_plan` / `Memory.referent_of` / `ReferenceClose` / `Meaning.role_mask` /
     `Layers._sums` reads). Keep decisions on device as masks or integer indices and read any
     host telemetry once at sentence end.
   - Replace the partial Inductor region workaround (`Models._enable_sentence_regions`, whose
     four look regions became unused after `77dfa7626c` moved exclusively to
     `Looks._run_compose_loop`) and per-brick `_bank_keys` recompiles with one shape-stable
     compiled sentence graph for forward and backward with zero graph breaks on
     `ArborStudio.local` (`B=8`, `MODEL_COMPILE=inductor`;
     [1.4→1.2 handoff §1](handoff/2026-12-04-item1-2-from-item1-4.md#1-the-compiled-sentence-regions-and-the-one-loop)).

3. **Parallel explore/exploit in the main compose loop.**
   Move every write that a trial path makes during a sentence onto that path's own
   `paths × streams` row inside `Looks._run_compose_loop`'s carried state so shared structures
   mutate only at sentence boundaries, then run greedy + `explorePaths` departures in parallel
   without `ThoughtTrialState` save/restore
   ([1.4→1.2 handoff §2](handoff/2026-12-04-item1-2-from-item1-4.md#2-paths-one-process-and-where-a-path-axis-belongs),
   [the explore-paths batching spec](2026-11-14-item1-5.md#the-explore-paths-as-rows-of-the-batch-alec-2026-11-19)).

4. **No live `torch.linalg` solves & solve-free SVD via Householder reflections.**
   - Implement Householder temporal verb factorization (`W = Q_out D Q_inᵀ`, reversed via
     `Q_in D⁺ Q_outᵀ`, restricted to the same active coordinates when masked) to replace
     `MeaningKernels.py`'s `torch.linalg.solve_ex`
     ([New Proposal for Language](2026-12-04-new-proposal-for-language.md#learn-the-vp-across-changes)).
     Verify predecessor reconstruction, forward prediction, runtime, and peak memory against
     small-block SVD pseudoinverses in unit tests (and compare against 1.3's solve-free LDU
     once item 1.3 lands).
   - Audit and eliminate remaining live non-`naive` `torch.linalg` solve/inverse calls
     (`Language.py`, `Layers.py`, `IndependentComponents.py`, `PositiveEvidence.py`,
     `Spaces.py`), confining `torch.linalg` strictly to Sigma/Pi `<naive>true</naive>` debugging
     paths and test references.

5. **Runtime batch calibration fix & remaining memory/hotspot cleanup.**
   - Fix `bin/BatchSizing.py` so two-point calibration accounts for post-expansion codebook
     activation (`32768 -> 127082` rows) rather than Brick-0 pre-expansion footprint alone, and
     align `<batchSize>` handling across `data/model.xml`, `data/BasicModel.xml`, and
     `Models.py`.
   - Trace the 8 GiB worker sweep limit since 1.4 if still reproducible, and time/address 1.4's
     untimed full/learned first Pi, Sigma sparsity with admission, and item 1 hot spots until the
     20 sent/s M4 Max goal is reached.

## 4. Rules

- One change at a time, measured and verified with targeted tests on `ArborStudio.local`. Do not
  run performance benchmarks unless requested or diagnosing what to optimize.
- Training results must equal the current path's to float tolerance on a fixed corpus and seed.
  Report any numerical differences with their cause; never adjust tolerances, skip, xfail, or
  pin seeds to pass tests.
- No second code path or legacy toggle switching between old and new implementations, except the
  existing `<naive>true</naive>` Sigma/Pi debug option for `torch.linalg` checks.
- Every new default goes in `data/model.xml` and `data/model.xsd`. Constants set by hand are
  powers of two.
- Reconstruction still runs on every sentence.
- Item 1.2 is built before item 1.3. Do not rework code that [the Sigma4 spec](2026-12-02-item1-3-sigma4.md)
  (section 5, step 1) removes, unless profiling shows it among the largest costs of a sentence.
- Docs describe what exists, in plain terms. Commit locally after each step; do not push.
- Complete `make test` runs once at item 1.2 landing. Do not modify `bin/`, `test/`, or `data/`
  while it runs.

## 5. Open with Alec

- Saving a part-read sentence across bricks (if padding turns out costly) remains out of scope for
  this plan and would be its own build later.
- Confirm whether `data/model.xml` should switch `<batchSize>` from `64` to `0` (runtime auto)
  now that `BatchSizing.py` is landed, matching `data/BasicModel.xml`.

## 6. Text for the implementer

~~~
Item 1.2: canonical GPU structures, break-free sentence graph, solve-free Householder SVD, and
20 sent/s on M4 Max (doc/plans/2026-12-03-item1-2-sentence-speed.md).

Target: B=8 with MODEL_COMPILE=inductor on ArborStudio.local, data/BasicModel.xml (math_chain).
Foundation already landed (3f816b5243 + 77dfa7626c): one sentence per row, once-per-brick
optimizer step, <occurrenceCapacity>=256 & runtime width, unified PerceptBank, _closure_plan in
eager, Looks._run_compose_loop (Looks.step removed), BatchSizing fallback, Fix #1 bucketing/chunking.

Ordered remaining steps (commit locally after each with targeted tests on ArborStudio.local):
1. Exclusive canonical GPU-resident structures (STM, MTM, LTM; PerceptualSpace,
   ConceptualSpace, SymbolSpace via SubSpace/SubSpaceView only; minimal BasicModel reading
   data/model.xml defaults) with zero data copies.
2. Full compiled sentence graph under MODEL_COMPILE=inductor with zero .item()/.tolist()/host-read
   or graph breaks (Looks._run_compose_loop + PartSpace._embed_ladder_word_major + Python loop).
3. Parallelize explore/exploit paths as paths x streams rows in Looks._run_compose_loop's carried
   state (shared writes only at sentence end; drop ThoughtTrialState save/restore).
4. Eliminate live non-naive torch.linalg solves; implement Householder SVD W = Q_out D Q_in^T
   and solve-free reverse Q_in D+ Q_out^T (active coordinates when masked) for the temporal verb
   map, keeping torch.linalg only under <naive>true</naive> Sigma/Pi debugging and offline SVD
   unit-test references.
5. Fix post-expansion batch calibration in BatchSizing.py and resolve remaining 8 GiB sweep / 1.4
   Pi/Sigma bottlenecks to hit 20 sent/s.

Keep reconstruction on every sentence. No skip, xfail, seed pinning, loosened tolerance, or
second code path. Defaults in data/model.xml and data/model.xsd, powers of two. Do not push.
~~~
