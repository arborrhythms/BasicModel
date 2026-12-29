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

## 2. Unfolding STM into `T` Temporal Delay Slices

### 2.1 Tensor Shape & Footprint

Replace the separate out-of-graph `STMChunks` tree bank and the ad-hoc `_concept_delay_{previous,current}` pair with one uniform temporal ring on `CognitiveState`:

```text
CognitiveState.trace : [B, T, V, 2]
```

- **`B`**: batch / lane count (e.g. `48`).
- **`T`**: fixed temporal depth (default **`T = 8`**, matching the current `stmCapacity = 8`).
- **`V`**: fixed total graph vertex count (percepts + concepts + symbols, e.g. `4096`).
- **`2`**: dual unsigned bilattice rails `(for, against) ∈ [0, 1]²`.

**Memory footprint (`bf16`):**

- `B = 48, T = 8, V = 4096, 2` rails × `2` bytes = **`6,291,456` bytes (`6.0 MiB`)**.
- Static shape, fully contiguous, branchless — ideal for `mlx-native` single-layout compilation.

### 2.2 Uniform Per-Round Shift & `1/8` Decay

Every operator round shifts the temporal ring uniformly by one slot:

- Slice `τ = 0` is the **current / newest** cognitive slice (`present`).
- Slices `τ = 1 … T - 1` hold the `T - 1` **previous rounds** (`delay_τ`), ordered strictly newest-to-oldest.
- Shifting is a fixed tensor shift (dropping `τ = T - 1`, advancing `τ → τ + 1`, writing the new slice at `τ = 0`).
- Temporal **recency decay** (`1/8` per round, matching `T = 8`) falls out of the slot position / uniform ring shift directly; no separate scalar recency counter or tree-slot compaction is needed.
- **Order and duplicates are free:** if the same word or concept is attended twice, it simply appears in two distinct `τ` slices with its exact temporal order preserved.

### 2.3 No Nursery Seats Required in `V`

Intermediate `R` (composed sentence intensions not yet committed to `LTM`) does **not** require allocating dynamic nursery seats inside the graph vocabulary `V`:

- All words of the sentence and all operators already live in `V`.
- An intermediate `R` is an activation pattern over `[V, 2]` — a **second temporal slice** inside the `T = 8` ring, with its constituent terms and operator live in `τ` slots within the same `[B, T, V, 2]` tensor.
- Consequently, the graph index space `V` remains strictly **stable** within every brick (zero mid-brick graph mutation, zero temporary concept allocation for STM).

### 2.4 What It Unifies

| Previously Separate Mechanism | Replaced By |
| --- | --- |
| `_concept_delay_previous` / `_concept_delay_current` | `trace[:, 1]` / `trace[:, 0]` (generalized to `τ = 0 … T - 1`) |
| `STMChunks` (`14` parallel `FIELDS` tensors, `[B, 2*C, ...]`) | `CognitiveState.trace` `[B, T, V, 2]` |
| Scalar recency tracking & slot compaction | Ring slice index `τ` and uniform per-round shift (`1/8` decay) |
| Out-of-graph STM ↔ graph bridging | Native slice reads over `V` inside the same tensor space |

> **Open verification item (to check during implementation):** verify whether `MTM` (`BindSymbolLinks` / `ReferenceLedger`) still needs out-of-ring slots for multi-sentence bindings, and confirm how `Proprioception`'s reserved rows (`CognitiveState.with_proprioception`) attach cleanly beside `[B, T, V, 2]` without aliasing `τ` slices.

---

## 3. Operator Contracts on `[B, T, V, 2]`

Every operator operates uniformly on `CognitiveState.trace` `[B, T, V, 2]` and respects **full concept opacity** (no indexing/slicing into concept coordinates except `.where` on reconstruction):

| Operator | Contract on `[B, T, V, 2]` |
| --- | --- |
| **Implicit `look` / acquisition** | Sensory Cortex fills the bottom vertices of the new `τ = 0` slice after the ring shifts; the previous state automatically moves to `τ = 1`. |
| **`activate(τ)`** *(unified former `enqueue`/`dequeue`)* | Re-injects the selected older slice `τ` into `τ = 0` at full activation while all existing slices shift down one round (decayed uniformly). |
| **Compose / binary `op`** | Reads operand activations from temporal slices (e.g. `τ` and `τ'`) and writes the resulting intermediate `R` pattern into the next `τ = 0` slice — **no nursery seat in `V`**. |
| **`store()`** | Commits the active slice's opaque concept/intension pattern (`τ = 0` or attended `τ`) to `LTM` (`Ideas`, deduplicated by unique opaque vector match, boosting activation on repeat). Credit-linked to `recall()` via `IdentityCredit.settle_birth(..., used=True)`. |
| **`recall()`** | Content-matches non-resident `LTM` entries (`~resident`) against the cue on the full opaque vector (no `.where`/coordinate slicing, no `weight` mutation), and writes the retrieved opaque concept/symbol activations directly into `τ = 0` of `CognitiveState.trace`. |
| **`remember()` / `forget()`** *(deferred)* | Remain **disabled** (`OperatorControl.DISABLED_TREE_OPERATORS`, tracked in `todo.md` `### OpenIssues`). When re-enabled later, they act strictly as MTM-only upweight/downweight duals. |
| **`act` / Summit + `N` `SummitHeads`** | Attention reads Attention Cortex (graph-only) + `CognitiveState.trace` (`[B, T, V, 2]`); writes **raw opaque post-symbolic values** directly to `MotorCortex` (including recalled activations that carry no `PERCEPTS` ID) and emits `N` opaque `SummitHeads` vectors participating in top-down descent. |

---

## 4. Migration Sequence & Guardrails

1. **Land opaque `MotorCortex` & `N`-head descent first** ([sibling spec](2026-12-29-opaque-motor-cortex-and-summit-heads.md)).
   - Integrate branch, verify CPU pytest, `scan-cpu` parity, idle GPU `make speed_gate`, and run `make age_gate` (`--epochs 2`) to confirm `0.58 s1_store_remember` (`store`/`recall` speaking `'Felix'`).
2. **Introduce `T`-slice `CognitiveState.trace` (`[B, T, V, 2]`, `T = 8`).**
   - First replace `_concept_delay_{previous,current}` with the `T = 8` ring and uniform per-round shift while keeping existing semantics intact.
   - Then migrate Attention reads, `activate(τ)`, compose `op`, `store()`, `recall()`, and Summit reads onto `CognitiveState.trace`.
   - Finally retire `STMChunks` (`bin/Memory.py`) and update the docs listed in Section 5.
3. **Preserve hard guardrails at every step:**
   - **Performance:** `make speed_gate` `STEADY >= 300 w/s` (`mlx-native`), **`0` warm program/MLX rebuilds**, always reporting the 4-line warm B1–B9 mean breakdown (`execute_s`, `out_noprep`, `prepare_s`, `Total` + `mlx_peak_mib`) on an idle machine.
   - **Concept opacity:** zero new indexing/slicing into concept vectors outside `.where` on reconstruction.
   - **Exact parity:** `BASICMODEL_DEVICE=cpu PYTHONPATH=bin:test .venv/bin/python3 test/check_ring_parity.py --engine scan-cpu --out /tmp/ring-parity-scan-cpu` passes exact sequential tick parity.
   - **No architectural bypasses:** no side-car readouts, no external STM mirrors, and no special-casing `recall()` outside the canonical loop.
   - **Disabled ops stay disabled:** keep `remember` and `forget` in `OperatorControl.DISABLED_TREE_OPERATORS`.

---

## 5. Documentation Update Checklist

When this spec is implemented, update the following documents (line numbers audited against `origin/main` at `03f4e797b5`):

| Document | Lines | What to Update |
| --- | --- | --- |
| [`doc/STM.md`](../STM.md) | 7, 11, 20, 63, 66, 98–166, 239–243, 402, 462–466, 1196, 1213 | Replace `STMChunks` 14-tensor / `2×stmCapacity` vine-tree contract, `enqueue`/`dequeue` wording, and unit-delay-only note with the `[B, T, V, 2]` (`T = 8`) temporal `CognitiveState` ring, uniform per-round shift, `activate(τ)`, and no-nursery-seat intermediate `R`. |
| [`doc/ModelLoop.md`](../ModelLoop.md) | 21, 24, 27, 49, 51, 78, 108, 122–130 | State the **three-cortex** contract (Sensory, Attention, Motor; `CognitiveState` not a 4th cortex); replace `Memory.STMChunks` and `enqueue`/`dequeue` rows in State Space, Loop, Attention, and Operator tables with `CognitiveState.trace` `[B, T, V, 2]`, `activate(τ)`, and opaque Summit `MotorCortex` writes. |
| [`doc/Attention.md`](../Attention.md) | 3–4, 18, 21, 47, 66, 173 | Update `CognitiveState` + `enqueue` framing to temporal `[B, T, V, 2]` slices; clarify Attention Cortex is graph-only (dual to Sensory), Attention reads Attention Cortex + temporal `CognitiveState`, and `MotorNetwork` receives raw opaque post-symbolic Summit writes plus `N` `SummitHeads`. |
| [`doc/Architecture.md`](../Architecture.md) | 940, 1555, 2770, 3245, 3328, 3470 | Replace `STMChunks.request_view`, `STMChunks.locate`, `STMChunks.bind_menu`, and `Memory.py` `STMChunks` ownership / `STM` table rows with `CognitiveState.trace` `[B, T, V, 2]` ring addressing and opaque vector matching. |
| [`doc/OperatorCatalogue.md`](../OperatorCatalogue.md) | 28, 58, 63–64, 90, 99 | Retire `enqueue`/`dequeue` entries in favor of implicit `look` + `activate(τ)`; update `act` description to opaque post-symbolic Summit writes; update `remember`/`forget` status (disabled MTM-only duals) and `store`/`recall` credit-linked contracts; update `System 1` and `THINKING` tier tables. |
| [`doc/Glossary.md`](../Glossary.md) | 219, 330, 420, 430, 437, 441–442, 447 | Replace `DecayingSTMState` / `STMChunks` and `enqueue`/`dequeue` definitions with the `T = 8` temporal `CognitiveState` ring (`[B, T, V, 2]`), three-cortex definitions, and `activate(τ)`. |
| [`doc/Spaces.md`](../Spaces.md) | 1677 | Replace the fourteen `STMChunks.FIELDS` `[batch, capacity, ...]` storage row with `CognitiveState.trace` `[B, T, V, 2]` (`T = 8`). |
| [`doc/Params.md`](../Params.md) | 81, 113, 556, 993 *(and check former 605, 958 refs)* | Remove `enqueue`/`dequeue` phrasing from `attentionBudget` and `language.rulesAvailable`; document `T` ring depth alongside `stmCapacity`; update `CognitiveState.with_proprioception` note and retire `STMChunks.request_view` reference. |
| [`doc/Language.md`](../Language.md) | 380, 458–470, 482, 752, 953, 994, 1343 | Replace `STMChunks.root` / `dequeue` / `next` / `enqueue` vine-tree operator prose with `activate(τ)` and uniform ring shift over `CognitiveState.trace`. |
| [`doc/stateEquation.md`](../stateEquation.md) | 203 | Note opaque post-symbolic `MotorCortex` signaling across ticks (and update state vector notation if `T` slices enter the formal equation). |
| [`todo.md`](../../todo.md) | 36–41, 99–110 | Update standing rule `Canonical STM/cognition loop` to the three-cortex / `[B, T, V, 2]` temporal `CognitiveState` + `activate(τ)` + `store`/`recall` + opaque `MotorCortex` contract; keep `### OpenIssues` synced as legacy concept-opacity sites and `remember`/`forget` are resolved. |
