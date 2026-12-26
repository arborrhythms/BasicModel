# Item 0.8 revised implementation — dual-rail intensions

The arithmetic decision is **independent bounded operations on POS and NEG**,
not signed arithmetic with cross-rail terms.

`Intensions.Intension` names the two vectors at Python interfaces. Tensor loops
carry their packed `[B, nodes, D, 2]` values in `STMChunks.INTENSION`.
`BUFFER` is the single-vector graph view, computed as `clamp_min(POS - NEG, 0)`.
Truth evidence, four-place OA/FA state, and wordline phase remain separate fields.
Old 26/28-column STM snapshots promote their old codes into POS with zero NEG.

Grammar kernels expose `compose_intension`; arithmetic and other ordinary
kernels act independently on the rails. Negation swaps the complete vectors,
including their forms, without complementing absent coordinates. In-place
operator stores, deferred tree evaluation, and tick-based root execution retain
both vectors. Recalled graph points are promoted at intake, and untouched
nodes keep their original values and gradient paths. Graph-tree
head carry and ascent preserve the intension rather than replacing it with a
codebook response. The WFF compiler collapses before combining a graph point
with independent extensional evidence. Closing and Ideas admission also use
the explicit boundary collapse.

Negation remains invertible on paired STM intensions. A collapsed graph point
has discarded information and is not advertised as an invertible negation.

Fixtures that constructed STM by assigning `BUFFER` directly now initialize
its canonical rail storage too. Negation fixtures now assert exact rail swaps,
not the superseded form complement. Added cases cover independent arithmetic,
nonzero opposing mass, sparsity, functional writes, and compiled edge collapse.

## Verification

- Baseline requested selection: **236 passed, 0 failed**.
  Receipt: `output/tests/20261225-110524-b6fac5/result.json`.
- First integration run: **233 passed, 3 failed** (old direct-storage fixtures).
  Receipt: `output/tests/20261225-111257-535b1d/result.json`.
- Expanded requested selection: **251 passed, 0 failed**, but source changed
  during the run, so this is not a final source receipt.
  Receipt: `output/tests/20261225-111709-84d4dd/result.json`.
- First Metal speed run: **201.5133736200581 w/s**, **0 graphs**, **0 program
  rebuilds**, **0 MLX rebuilds** over nine scored bricks. This fails the
  **290.98 w/s** threshold. CPU test jobs were running concurrently.
  Log: `output/benchmarks/item08-dual-rails/contended-1.log`.

Final requested selection: **246 passed, 0 failed**, including ten new rail
cases, with a source-stable receipt:
`output/tests/20261225-113323-ad19a1/result.json`.

Additional checks:
- Root execution: **10 passed, 0 failed**;
  `output/tests/20261225-112824-8a446d/result.json`.
- Memory/checkpoint/export: **5 passed, 0 failed**;
  `output/tests/20261225-112958-7c6d39/result.json`.
- Execution, deferred evaluation, and operator stores: **20 passed, 0 failed**.
  The intermediate receipt reports `source_changed` because the final event
  admission adjustment was made during this run:
  `output/tests/20261225-112958-df2650/result.json`.

The sentence-learning fixture now records the originating model with each
snapshot. A cold cut-cache miss can train another model during construction;
its operation identities must not be interpreted using the sentence model's
catalogue. Every original coverage and equality assertion is retained.

A second Metal run reached **261.53 w/s** with zero graphs, program rebuilds,
or MLX rebuilds, still below the threshold. A separate Metal benchmark was
confirmed running concurrently, so this is not an uncontended acceptance
measurement. Log: `output/benchmarks/item08-dual-rails/contended-2.log`.

A third attempt began after the competing benchmark exited, but two new
Metal benchmark processes started during its prewarming pass. Only this
task's measurement was stopped; the other processes were left untouched.
Partial log: `output/benchmarks/item08-dual-rails/interrupted-contended-3.log`.

The next run, after the competing Metal job exited, reached **262.75575758735266
w/s**, with zero rebuilds. An unchanged-HEAD overlay of `5a7470bdac` reached
**279.8172483994937 w/s**, also below the unchanged **290.98 w/s** threshold.
These receipts are retained as `waited-before-batching.log` and
`baseline-before-batching.log` in the same benchmark directory.

The modifier path now batches its graph, POS and NEG restrictions along an
independent leading axis, eliminating duplicate kernel dispatch while retaining
all three original calculations. Post-batching verification:
- **48 passed, 0 failed**, including indexical prerequisites and paired stores:
  `output/tests/20261225-125507-db2990/result.json`.
- **259 passed, 0 failed**, including the remaining requested files and
  host-read boundaries: `output/tests/20261225-125651-966d75/result.json`.
Together these cover all eight requested files on the final source.

After the other test workers exited, the post-batching Metal gate reached
**265.75718187740523 w/s** over **9** scored bricks,
with **0 graphs**, **0 program rebuilds** and
**0 MLX rebuilds**. It failed the unchanged **290.98 w/s** threshold:

```text
RuntimeError: measurement rejected: STEADY 265.76 words/s < --min-words-s 290.98
make: *** [speed_gate] Error 1
```

Receipt: `output/benchmarks/item08-dual-rails/post-batching.json`.
Full log and traceback: `output/benchmarks/item08-dual-rails/post-batching.log`.

**Acceptance is incomplete:** functional checks pass, but the required speed
gate remains failing. The unchanged baseline also missed the threshold; the
revised implementation remains slower than that baseline in these measurements.
The full default suite was not rerun for this revision. Changes are local on
`main` above `5a7470bdac`; no commit or push has been made.


## Dual-rail batching investigation

Ran the existing workload with `make speed_gate
SPEED_GATE_ARGS='--four-cortices --host-profile /private/tmp/item08-dual-rail-profile'`.
This instrumented run is diagnostic, not an acceptance measurement. It reached
257.79040010205614 w/s with zero rebuilds; profiling changes host overhead.
Across its nine scored bricks, `compose_intension`, `compose_blocks`, and
`RootExecution._apply_intension` each had **zero calls**. The recording path
called `_attach_tree` 18 times and `scoped_truth` 18 times. These host counts alone do not establish whether compiled execution contains
this work. The earlier inference that the composer was irrelevant to the gate
was unjustified; see the uncompiled execution audit below. Python call counts do not count work inside the compiled MLX program.

An isolated candidate folds POS/NEG into the batch dimension without changing
feature width. It was compared with the current independent calls on CPU,
with one thread, using `torch.utils.benchmark.Timer.blocked_autorange`.
All six forward comparisons were exact. Operand and parameter gradients were
checked at PyTorch's default tolerances without changing those tolerances.

Both shapes have batch 48 and width 64; the table varies node count.
ATen counts are logical dispatches in eager execution, not fused device kernels.
Times are median microseconds, illustrative microbenchmarks rather than a claim
about compiled MLX throughput.

| Operator | Nodes | ATen calls, separate → batched | CPU μs, separate → batched | Gradient check |
| --- | ---: | ---: | ---: | --- |
| add | 1 | 16 → 14 | 68.25 → 60.86 | pass |
| multiply | 1 | 16 → 14 | 66.85 → 61.41 | pass |
| surface | 1 | 98 → 55 | 176.55 → 127.21 | pass |
| add | 64 | 16 → 14 | 2952.17 → 2885.36 | pass |
| multiply | 64 | 16 → 14 | 2832.01 → 2920.33 | pass |
| surface | 64 | 98 → 55 | 4032.92 → 4141.41 | FAIL |

The large surface case failed the parameter-gradient comparison: maximum
absolute difference 0.00046539306640625 and relative difference
5.015643637307221e-06, exceeding the original default tolerances. No assertion
or tolerance was relaxed. Batching changes reduction order; no corresponding
runtime change has been adopted.

**Conclusion:** folding rails can reduce dispatch overhead for small eager
kernels, but stacking and larger batches can erase that advantage. This does not establish the cost of the required synchronous word-tree
execution. Its coverage must be verified before interpreting the gate as a
measurement of the complete architecture. This
investigation does not establish a precise memory-versus-arithmetic breakdown
inside the compiled native scan.

Artifacts: `output/benchmarks/item08-dual-rails/investigation/` contains the
candidate script, numeric results, full host log, nine scored profiles, and a
call-count summary. No production code or tests changed during this investigation;
the prior functional receipts and outstanding uninstrumented speed failure remain
applicable.


## Correction: uncompiled WFF execution audit

At the user's request, reran the sentence workload with `MODEL_COMPILE=none`,
MPS/bf16, batch 48, four sentences per brick, the unchanged dataset seed 1,
sigma-pi cost critic, four cortices, two bricks, and `--host-profile`.
The measured second brick made 120 `GraphTree.attach` calls, 120
`GraphTree.finish` calls, 120 `GraphPump.imagine` calls, 120
`MTMTree.descend` calls, and 120 conceptual `Spaces.descend` calls.
It made zero calls to `WffCompiler.serial/evaluate`, `WffFrontier.compose`,
`GrammarLayer.compose_intension`, `TreeEvaluation.evaluate`, or
`RootExecution._apply_intension`. This is now an eager call trace, not an
inference from absent Python calls in a compiled program. There were 480
`collapse_edge` calls: dual-rail storage/boundary work is present even though
the general composer is not exercised.

The actual field descent travels through MTM association messages and
SS/CS/PS inversion. `MTMTree.descend` reads association rows, validity, masses,
and focused activity; it does not interpret the STM word-tree operators.
`SentenceAttends` enables WFF evaluation conditionally through `parallel_wff`
or `project_enabled`. `Models.enable_root_execution` installs an optional
executor, called after the rounds in `SentenceAttends`, rather than
unconditionally at every descent.

The user's architectural requirement is that every sentence builds a WFF
word-tree and executes it synchronously at descent to produce intension and
extension. The observed default benchmark path therefore exposes a wiring and
coverage gap relative to that requirement. Missing evaluator execution must
not be used to dismiss its optimization or to certify the complete architecture.
The earlier conclusion that batching cannot address the relevant performance
problem is withdrawn. The isolated eager batching results remain valid only
for the kernels and shapes actually exercised.

Receipts: `output/benchmarks/item08-dual-rails/investigation/eager/`.
No production code changed in this audit, and the wiring gap is not repaired.

## Synchronous execution prototype: not yet complete

The new `WffExecution` prototype is called unconditionally before descent and
carries separate intension and extension caches. Its dependency frontier
executes children before parents and shares readiness between the two faces.
It does **not yet satisfy** the user's stronger ordered graph-execution
contract: physical-slot frontier order is not inorder traversal, and several
extension operations are still code-coordinate field calculations rather
than applications on graph operands. A final realization on the graph does
not repair that distinction. The independent negation consistency fixture is
useful but does not certify graph-side execution of all declared operators.

A pure bounded recurrence was added to the MLX page recorder and native
lowerer. The small native MLX fixture matches eager execution exactly, and
the seven-test WFF selection passed in
`output/tests/20261225-154700-1f4ff3/result.json`, including zero host reads
during page recording. Later projection-view changes require their own
receipts. The unchanged speed gate encountered unsupported nested control
flow, then previously unexercised arithmetic lowerings (`log1p`, `atanh`,
`repeat`); these paths have been adapted, but no successful full speed
receipt exists for this prototype. Broader backend verification also exposed
an `identity map requires finite coordinates in [0, 1]` failure in serialized
training replay. Do not treat the prototype as accepted or the earlier speed
measurements as measurements of its corrected workload. No commit or push
has been made.
