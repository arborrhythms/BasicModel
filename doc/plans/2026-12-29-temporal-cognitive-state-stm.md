# Unfolding STM into Temporal Delay Slices of `CognitiveState`

**Status:** Spec (design ready; sequenced after opaque `MotorCortex` & `N`-head descent)  
**Date:** 2026-12-29  
**Baseline:** `origin/main` (`03f4e797b5`)  
**Sibling Spec:** [`2026-12-29-opaque-motor-cortex-and-summit-heads.md`](2026-12-29-opaque-motor-cortex-and-summit-heads.md)

---

## 1. Three-Cortex Model & Conscious State

The architecture has **three cortices**, not four:

| Component | Position | Contract |
| --- | --- | --- |
| **Sensory Cortex** (`SensoryCortex` / `BasicPercepts`) | Bottom of graph | Graph-only; fills the bottom of `CognitiveState` with located occurrences. |
| **Attention Cortex** (`Cortex` / `AttentionRF`) | Top of graph (dual to Sensory Cortex) | Graph-only; folded from the stable Σ/Π graph. |
| **Motor Cortex** (`MotorCortex`) | Output side | Written directly by **Attention** at Summit with raw opaque post-symbolic values (no percept IDs, no tree structure). |
| **`CognitiveState`** | Conscious-side live state | **Not a fourth cortex** — the live activation trace across all percepts, concepts, and symbols on the stable graph, extended in time to carry STM directly. |

Readiness contracts across one subjective cycle:

| Stage | Contract |
| --- | --- |
| **Start of Summit** | Sensory Cortex and Attention Cortex are ready (both graph-only). |
| **During Summit** | Attention reads Attention Cortex + temporal `CognitiveState` (STM); writes raw opaque post-symbolic values to Motor Cortex and emits `N` opaque attention heads (`SummitHeads`). |
| **End of Summit / Descent** | Motor Cortex holds opaque post-symbolic output values; `N` opaque attention heads participate in top-down descent. |

Keeping fast-varying STM out of the *graph topology* (weights/edges/references) while placing it in the *activation tensor* over the fixed graph keeps the Σ/Π graph static and compiled-friendly while opening STM automatically to the entire cognitive chain.

---

## 2. Paired Temporal Ring: Extensional Trace + Internal/External Focus

Replace the separate out-of-graph `STMChunks` tree bank, the ad-hoc `_concept_delay_{previous,current}` pair, and the narrow 64-row `Proprioception.focus_seats` buffer with a **paired temporal ring** on `CognitiveState`:

```text
CognitiveState.trace : [B, T, V, 2]       # cached extensional graph activations
CognitiveState.focus : [B, T, H, D + 1]   # internal & external points of concentration
```

- **`B`**: batch / lane count (e.g. `48`).
- **`T`**: fixed temporal depth (default **`T = 8`**, matching the current `stmCapacity = 8`).
- **`V`**: fixed total graph vertex count (percepts + concepts + symbols, e.g. `4096`).
- **`2`**: dual unsigned bilattice rails `(for, against) ∈ [0, 1]²`.
- **`H`**: attention head count (`architecture.attentionHeads`).
- **`D + 1`**: opaque signed concept/intension vector (`D`, e.g. `256`) plus continuous order (`1`), matching `SummitHeads.encode`.

### 2.1 Memory Footprint (`bf16`, `B = 48, T = 8, V = 4096, D = 256`)

- **`trace` (`[B, T, V, 2]`):** `48 × 8 × 4096 × 2 × 2` bytes = **`6.0 MiB`**.
- **`focus` (`[B, T, H, D + 1]`):** `48 × 8 × 257 × 2` bytes ≈ **`192 KiB` per head** (`~30×` smaller than `trace`).
- Both tensors are static, contiguous, and branchless — ideal for `mlx-native` single-layout compilation.

### 2.2 Uniform Per-Round Shift, `τ = 0`-Only Descent & `1/8` Decay

Every operator round shifts both rings uniformly by one slot:

- Slice `τ = 0` is the **current / newest** cognitive slice (`present`).
- Slices `τ = 1 … T - 1` hold the `T - 1` **previous rounds** (`delay_τ`), ordered strictly newest-to-oldest.
- Shifting drops `τ = T - 1`, advances `τ → τ + 1`, and writes the new slice at `τ = 0`.
- **Descend `τ = 0` only:** `model.reverse` runs once per round on `trace[:, 0]` (`[B, V, 2]`), keeping Descent FLOPs identical to `[B, 2, V, 2]` (do **not** descend `[B * T, V, 2]`). Slices `τ = 1 … T - 1` keep their already-materialized extensions cached — exact within every brick because `Σ`/`Π` weights are frozen mid-brick.
- Temporal **recency decay** (`1/8` per round, matching `T = 8`) falls out of the slot position / uniform ring shift directly; no separate scalar recency counter or tree-slot compaction is needed.
- **Order and duplicates are free:** attending the same word or concept twice places it in two distinct `τ` slices with its exact temporal order preserved.

### 2.3 Internal & External Points of Concentration (Exact `R`, No Nursery Seats in `V`)

A flat `[V, 2]` slice alone is an unordered bag of vertex activations and cannot distinguish `part(A, B)` from `part(B, A)` or hold arbitrarily nested parse trees without lossy projection (especially on a sparse young graph). `CognitiveState.focus` solves this directly by generalizing the existing `SummitHeads` / `Proprioception.summit_record` buffer (`(dim + 1) * heads + 4`) to hold **both external and internal attention**:

- **External attention:** heads directed outward at perception (`SummitHeads.perceive` / `blend_errors` against `world`).
- **Internal attention:** opaque `(idea, order)` focus vectors held across `τ = 0 … T - 1` for attended percepts, `recall()`ed memories, and non-commutatively contracted `op(I1, I2)` intensions — **no nursery seats in `V`** and no lossy top-$k$ projection error at age `0.54`.
- **Retires `focus_seats`:** because `8 × 257 = 2,056` exceeds the legacy `Proprioception.SEATS = 256` table, the temporal ring extends `Proprioception.summit_record` (already outside the 256-row table) and retires the 64-row `Proprioception.focus_seats` slice.
- **One-matmul bridge:** `SummitHeads.project_heads(idea, order, basis)` projects any `(idea, order)` vector into `[V, 2]` in a single branchless matmul; extensional ops (`intersection`, `union`, `not`, `activate(τ)`) operate directly on `trace[:, τ]` without re-projection or intervening graph adjustments.

### 2.4 Simultaneous Intension + Extension & `parallelWff` Benchmark Hypothesis

Earlier `architecture.parallelWff` (`wffAssignments=8`) and `0.8.2` wave-EOS paired-WFF experiments added extra `understand(node)` / EOS waves and lost throughput (`90.97–261.80 w/s` vs. `~309 w/s` baseline). With the paired ring, each slice's intension (`focus[:, τ]`) and materialized extension (`trace[:, τ]`) advance together:

- When a new intension lands at `τ = 0`, its extension is written immediately into `trace[:, 0]` (via `project_heads` or direct bilattice ops over cached `trace[:, τ]`).
- Descent then runs as a **single `[B, V, 2]` kernel on `trace[:, 0]`** with **zero intervening graph adjustment**.
- Older STM extensions (`τ = 1 … T - 1`) remain live and reusable for free across rounds.

Whether this yields a net speed win (and unlocks simultaneous intension/extension execution faster than retired `parallelWff`) is an explicit benchmark hypothesis checked against `make speed_gate` (`STEADY >= 300 w/s`, `0` warm rebuilds).

### 2.5 What It Unifies

| Previously Separate Mechanism | Replaced By |
| --- | --- |
| `_concept_delay_previous` / `_concept_delay_current` | `trace[:, 1]` / `trace[:, 0]` (generalized to `τ = 0 … T - 1`) |
| `STMChunks` (`14` parallel `FIELDS` tensors, `[B, 2*C, ...]`) | Paired `trace` `[B, T, V, 2]` + `focus` `[B, T, H, D + 1]` |
| `Proprioception.focus_seats` (`64` narrow rows) | `focus` ring extending `Proprioception.summit_record` |
| Scalar recency tracking & slot compaction | Ring slice index `τ` and uniform per-round shift (`1/8` decay) |
| Out-of-graph STM ↔ graph bridging | Native `trace[:, τ]` reads + `SummitHeads.project_heads` |

> **Open verification item (to check during implementation):** verify whether `MTM` (`BindSymbolLinks` / `ReferenceLedger`) still needs out-of-ring slots for multi-sentence bindings, and confirm how `Proprioception`'s remaining rows (`LOOP_ROWS`, clock, last stroke, `latch_seats`) attach cleanly beside the paired ring without aliasing `τ` slices.

---

## 3. Operator Contracts on the Paired Ring

Every operator operates uniformly on `CognitiveState.trace` `[B, T, V, 2]` and `CognitiveState.focus` `[B, T, H, D + 1]`, respecting **full concept opacity** (no indexing/slicing into concept coordinates except `.where` on reconstruction):

| Operator | Contract on `(trace, focus)` |
| --- | --- |
| **Implicit `look` / acquisition** | Sensory Cortex fills the bottom vertices of the new `trace[:, 0]` slice after the ring shifts; the corresponding `(idea, order)` lands in `focus[:, 0]`, and prior slices move to `τ + 1`. |
| **`activate(τ)`** *(unified former `enqueue`/`dequeue`)* | Re-injects the selected older slice `τ` (`trace[:, τ]` and `focus[:, τ]`) into `τ = 0` at full activation while existing slices shift down one round (decayed uniformly), without re-projecting or re-descending. |
| **Compose / binary `op`** | Non-commutatively contracts operand intensions from `focus[:, τ]`, `focus[:, τ']` into one exact opaque `(idea, order)` written to `focus[:, 0]`, and writes the matching extensional pattern into `trace[:, 0]` (via `project_heads` or direct bilattice op) — **no nursery seat in `V`**. |
| **`store()`** | Commits the active slice's opaque concept/intension vector (`focus[:, 0]` or attended `τ`) to `LTM` (`Ideas`, deduplicated by unique opaque vector match, boosting activation on repeat). Credit-linked to `recall()` via `IdentityCredit.settle_birth(..., used=True)`. |
| **`recall()`** | Content-matches non-resident `LTM` entries (`~resident`) against the cue on the full opaque vector (no `.where`/coordinate slicing, no `weight` mutation); writes the retrieved opaque vector directly into `focus[:, 0]` and projects its activations into `trace[:, 0]`. |
| **`remember()` / `forget()`** *(deferred)* | Remain **disabled** (`OperatorControl.DISABLED_TREE_OPERATORS`, tracked in `todo.md` `### OpenIssues`). When re-enabled later, they act strictly as MTM-only upweight/downweight duals. |
| **`act` / Summit + `N` `SummitHeads`** | Attention reads Attention Cortex (graph-only) + `(trace, focus)`; writes **raw opaque post-symbolic values** directly to `MotorCortex` (including recalled activations that carry no `PERCEPTS` ID) and emits `N` opaque `SummitHeads` vectors participating in top-down descent on `trace[:, 0]`. |

---

## 4. Migration Sequence & Guardrails

1. **Land opaque `MotorCortex` & `N`-head descent first** ([sibling spec](2026-12-29-opaque-motor-cortex-and-summit-heads.md)).
   - Integrate branch, verify CPU pytest, `scan-cpu` parity, idle GPU `make speed_gate`, and run `make age_gate` (`--epochs 2`) to confirm `0.58 s1_store_remember` (`store`/`recall` speaking `'Felix'`).
2. **Introduce the paired temporal ring (`trace` `[B, T, V, 2]` + `focus` `[B, T, H, D + 1]`, `T = 8`).**
   - First replace `_concept_delay_{previous,current}` with the `T = 8` `trace` ring (descending `τ = 0` only) and uniform per-round shift while keeping existing semantics intact.
   - Extend `Proprioception.summit_record` to carry the `focus` ring (`[B, T, H, D + 1]`) for internal & external points of concentration and retire the 64-row `Proprioception.focus_seats`.
   - Then migrate Attention reads, `activate(τ)`, compose `op`, `store()`, `recall()`, and Summit reads onto `(trace, focus)` via `SummitHeads.project_heads`.
   - Finally retire `STMChunks` (`bin/Memory.py`) and update the docs listed in Section 5.
3. **Benchmark hypothesis & hard guardrails:**
   - **Performance (`parallelWff` benchmark hypothesis):** test whether simultaneous intension (`focus`) + cached extension (`trace`) with single-kernel `τ = 0` Descent beats baseline throughput without re-introducing the extra waves that slowed `architecture.parallelWff` / `0.8.2` wave-EOS paired-WFF. Require `make speed_gate` `STEADY >= 300 w/s` (`mlx-native`), **`0` warm program/MLX rebuilds**, always reporting the 4-line warm B1–B9 mean breakdown (`execute_s`, `out_noprep`, `prepare_s`, `Total` + `mlx_peak_mib`) on an idle machine.
   - **Concept opacity:** zero new indexing/slicing into concept vectors outside `.where` on reconstruction.
   - **Exact parity:** `BASICMODEL_DEVICE=cpu PYTHONPATH=bin:test .venv/bin/python3 test/check_ring_parity.py --engine scan-cpu --out /tmp/ring-parity-scan-cpu` passes exact sequential tick parity.
   - **No architectural bypasses:** no side-car readouts, no external STM mirrors, and no special-casing `recall()` outside the canonical loop.
   - **Disabled ops stay disabled:** keep `remember` and `forget` in `OperatorControl.DISABLED_TREE_OPERATORS`.

---

## 5. Documentation Update Checklist

When this spec is implemented, update the following documents (line numbers audited against `origin/main` at `03f4e797b5`):

| Document | Lines | What to Update |
| --- | --- | --- |
| [`doc/STM.md`](../STM.md) | 7, 11, 20, 63, 66, 98–166, 239–243, 402, 462–466, 1196, 1213 | Replace `STMChunks` 14-tensor / `2×stmCapacity` vine-tree contract, `enqueue`/`dequeue` wording, and unit-delay-only note with the paired temporal ring (`trace` `[B, T, V, 2]` + `focus` `[B, T, H, D + 1]`, `T = 8`), `τ = 0`-only Descent, uniform per-round shift, `activate(τ)`, and no-nursery-seat intermediate `R`. |
| [`doc/ModelLoop.md`](../ModelLoop.md) | 21, 24, 27, 49, 51, 78, 108, 122–130 | State the **three-cortex** contract (Sensory, Attention, Motor; `CognitiveState` not a 4th cortex); replace `Memory.STMChunks` and `enqueue`/`dequeue` rows in State Space, Loop, Attention, and Operator tables with `(trace, focus)`, `focus` extending `Proprioception.summit_record` (retiring `focus_seats`), `activate(τ)`, and opaque Summit `MotorCortex` writes. |
| [`doc/Attention.md`](../Attention.md) | 3–4, 18, 21, 47, 66, 173 | Update `CognitiveState` + `enqueue` framing to the paired `(trace, focus)` temporal ring; clarify internal vs. external points of concentration extending `Proprioception.summit_record` (retiring `focus_seats`), graph-only Attention Cortex (dual to Sensory), and raw opaque post-symbolic `MotorNetwork` writes plus `N` `SummitHeads`. |
| [`doc/Architecture.md`](../Architecture.md) | 940, 1555, 2770, 3245, 3328, 3470 | Replace `STMChunks.request_view`, `STMChunks.locate`, `STMChunks.bind_menu`, and `Memory.py` `STMChunks` ownership / `STM` table rows with `CognitiveState.trace` `[B, T, V, 2]` ring addressing, `focus` points of concentration, and opaque vector matching. |
| [`doc/OperatorCatalogue.md`](../OperatorCatalogue.md) | 28, 58, 63–64, 90, 99 | Retire `enqueue`/`dequeue` entries in favor of implicit `look` + `activate(τ)`; update `act` description to opaque post-symbolic Summit writes; update `remember`/`forget` status (disabled MTM-only duals) and `store`/`recall` credit-linked contracts; update `System 1` and `THINKING` tier tables. |
| [`doc/Glossary.md`](../Glossary.md) | 219, 330, 420, 430, 437, 441–442, 447 | Replace `DecayingSTMState` / `STMChunks` and `enqueue`/`dequeue` definitions with the paired `T = 8` temporal ring (`trace` `[B, T, V, 2]` + `focus` `[B, T, H, D + 1]`), three-cortex definitions, and `activate(τ)`. |
| [`doc/Spaces.md`](../Spaces.md) | 1677 | Replace the fourteen `STMChunks.FIELDS` `[batch, capacity, ...]` storage row with paired `trace` `[B, T, V, 2]` + `focus` `[B, T, H, D + 1]` (`T = 8`), noting retirement of `Proprioception.focus_seats` in favor of extending `summit_record`. |
| [`doc/Params.md`](../Params.md) | 81, 113, 556, 993 *(and check former 605, 958 refs)* | Remove `enqueue`/`dequeue` phrasing from `attentionBudget` and `language.rulesAvailable`; document `T` ring depth alongside `stmCapacity`; update `useProprioception` / `with_proprioception` note to extend `summit_record` and retire `focus_seats`; retire `STMChunks.request_view` reference. |
| [`doc/Language.md`](../Language.md) | 380, 458–470, 482, 752, 953, 994, 1343 | Replace `STMChunks.root` / `dequeue` / `next` / `enqueue` vine-tree operator prose with `activate(τ)` and uniform ring shift over `CognitiveState.trace`. |
| [`doc/stateEquation.md`](../stateEquation.md) | 203 | Note opaque post-symbolic `MotorCortex` signaling across ticks (and update state vector notation if `T` slices enter the formal equation). |
| [`todo.md`](../../todo.md) | 36–41, 99–110 | Update standing rule `Canonical STM/cognition loop` to the three-cortex / `[B, T, V, 2]` temporal `CognitiveState` + `activate(τ)` + `store`/`recall` + opaque `MotorCortex` contract; keep `### OpenIssues` synced as legacy concept-opacity sites and `remember`/`forget` are resolved. |
