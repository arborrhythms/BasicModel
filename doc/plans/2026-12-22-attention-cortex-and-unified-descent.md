# Attention Cortex, Unconditional Summit Network & A/B/C Two-Way Pump (Item 1.0)

Status: **Final design spec (2026-12-22).** Synthesizes Alec's Attention, three-cortex, and `twoWayPump` rulings on top of [FormalSpec](../FormalSpec.md), [ModelLoop](../ModelLoop.md), [stateEquation](../stateEquation.md), [Attention on Cognitive State](2026-12-20-attention-on-cognitive-state.md), [Two-Way Pump & STM Roots](2026-12-20-two-way-pump-and-stm-roots.md), and [Online Critic & Zero-Tape Credit](2026-12-21-online-critic-zero-tape-and-full-bandwidth.md). Linked under **Item 1.0** pending sign-off of the remaining Metal gates ([Testing](../Testing.md)).

## 1. Canonical A / B / C `twoWayPump` Cycle

The cognitive pump coordinates **four** bounded cortices around the **Cognitive State** (**tentative parallel with consciousness:** encompassing Conceptual State `CS`, `STM`, and `MTM`):

- **Attention Cortex (`AC`):** the **dual of Sensory Cortex (`PS`)**, determined from the graph activation (`CS`, including bias/surprise + sparse learned `Ports`) and modulated by the world-lifted input against the mind's held state using the same $(\alpha_{\text{world}}, \alpha_{\text{mind}})$ quadratic/rational parameters (`SensoryField.combine_top_down`). Read by Summit Attention.
- **Motor Cortex (`MC`):** written unconditionally and non-blockingly from Summit Attention (`0 = silence`). Drains asynchronously to the world.
- **Sensory Cortex (`PS`, in `PerceptualSpace`):** holds the **conjunction of top-down attention and bottom-up sensation** (`combine_top_down`, $z(I, O)$).
- **Reconstruction Cortex (`RC`, in `PerceptualSpace`):** holds the **top-down inversion of cognition** used for reconstruction error — currently storing the initial open-awareness round, cleanly separated from `PS`. Enriching `RC` across successive attention rounds via coverage-weighted accumulation is deferred to [FutureWork](../FutureWork.md#sentence-end-global-input-reconstruction-from-look-alec-2026-12-22-future-work).

Summit emits $H$ = `architecture.attentionHeads` (default `1`, CLI `--attention-heads`) `(idea, order)` head(s); those heads share one Sensory Cortex and one Attention Cortex. Each head is a single point $(\mathrm{idea}_h,\mathrm{order}_h)$ in conceptual space. Its projection $O_h$ meets the shared sensory input in the following tick, giving each head its own contact state $s_h=(z(I,O_h),e_{\mathrm{mind},h})$. Coincident requests can give identical states. The physical request combines projections by `amax_h` per pole.

These four cortices operate across three phases:

- **A — Encounter (bottom-up & top-down):**
  - `ascent: world → mind` — Sensory Cortex (`PS`) and Order-0 Proprioception lift through `CS` via `Π`/`Σ`, writing the co-emergent (TD/BU) state and surprise into **Attention Cortex (`AC`)**.
  - `descent: mind → world` — on **Tick 0 (Opening)**, Descent holds **open awareness** (`O = (1, 1)`, `α_mind = 0`) so initial perception is never over-constrained before evidence enters `CS`.
- **B — Summit (turn-around):**
  - **World update:** cached during the sentence (indexed sensory bank / world state).
  - **Mind update:** **one unconditional Attention network** reads **Attention Cortex** (filled from A's co-emergent TD/BU graph, plus `STM`/`MTM`) and emits three unconditional outputs:
    1. **Graph activation (`H` attention heads, default `H = 1`)** — `(idea ∈ [-1, 1]^{concept_dim}, order ∈ [0, L - 1])` written to `CS` (`0` = leave unhighlighted / open awareness).
    2. **Language Cortex (`Operator*`)** — discrete choice over cognitive, `STM`, `MTM`, and control operators (`enqueue`, grammar rules, `bind`, `query`, `imagine`, `done`, `idle`). **`look` and `act` are retired as pass-through discrete menu entries.**
    3. **Motor Cortex (`act`)** — non-blocking write from Summit to `MC` (`0` = silence; external production drains asynchronously without stalling cognitive rounds).
- **C — Return / Reconstruction (top-down & bottom-up):**
  - `descent: mind → world` — applies chosen operators and `extend()`s the activated attention heads down through `CS` to Sensory Cortex (`.what` / `.where`).
  - `ascent: world → mind` — lifts the world's return together with proprioceptive feedback.
  - **Error tie-in:** C reconstructs A, tying in lag-1 **mind-error** (reconstruction of A's ascent) and **world-error** (reconstruction of A's descent).

**Steady-state pipelining (`1×` compute):** In steady state, **`C(t) ≡ A(t + 1)`** — each cognitive round executes **only 1 Ascent + 1 Descent** (never `2×`). Tick 0 runs `A(0)` with open-awareness Descent, Summit `B(0)` runs Attention, and `C(0) = A(1)` simultaneously reconstructs `A(0)` (tying in lag-1 errors) and supplies the encounter for Summit `B(1)`.

```text
  A (Encounter)                       B (Summit)                            C (Return ≡ next A)
  ─────────────                       ──────────                            ───────────────────
  Sensory (PS) + Proprio                                                    Descent: apply ops +
       │ ascent (world → mind)        World update (cached per sentence)       extend() active heads
       ▼                                                                       CS ──► Sensory (PS)
  CS (TD/BU) ──► Attention Cortex ──► [ Single Unconditional Attention ]    Ascent: world → mind
       ▲            (narrowed CS)       ├──► H heads (idea, order) → CS        (reconstructs A;
       │                                ├──► Language Cortex (Operator*)       ties in mind &
       │ descent (mind → world;         └──► Motor Cortex (non-blocking;       world error)
       │ open awareness on Tick 0)              0 = silence)
                                                   │
                                                   ▼ async drain
                                                 World
  Proprioception (t + 1) ◄── Rollover: H heads, Language op choice, stroke (.where, strength, fill)
```

Because **Ascent** writes to **Attention Cortex** and **Descent** / **Summit** write to disjoint targets (**Sensory Cortex**, **Motor Cortex**, **Language Cortex**, and `CS` heads), the upward and downward passes avoid output-buffer contention.

## 2. Input to Attention — Attention Cortex (Prototype Scope)

The input to the Summit Attention network is **Attention Cortex** (narrowed `CS` with bias/surprise and sparse learned `Ports`, with `STM`/`MTM` either folded into Attention Cortex or read alongside it), with no side-channel bypasses:

1. **Remove 3-bit `control_phase`:** Retire the hardcoded `control_phase` side-channel appended to the critic input at [AttentionNetwork.py:810](../../bin/AttentionNetwork.py#L810) (`unread / pending / painted`). Those exact signals already belong to `Proprioception` (`words_left`, `unit_pending`, `motor_fill`).
2. **Proprioception as a true Order-0 modality:** Retire `AttentionNetwork`'s direct `encoded.proprio` bypass. [Proprioception.py](../../bin/Proprioception.py) already seats `256` rows into Order-0 `Σ`; at **Rollover**, Proprioception records:
   - the previous Summit outputs: the `H` emitted `(idea, order)` head(s) (replacing opaque `focus_seats`) and the **Language Cortex** operation choice (`last_op`),
   - motor feedback from `MC` (last stroke `.where`, emitted strength, `motor_room`, `motor_fill`),
   - loop state (`LOOP_ROWS`: `did_not_run`, `words_left`, `unit_pending`, `motor_room`),
   - pump clock `now`,
   - global discrepancy scalars `(e_mind, e_world)` ([stateEquation](../stateEquation.md)), and
   - the `LATCH_ROWS` internal proprioceptive RNN state ([Attention on Cognitive State](2026-12-20-attention-on-cognitive-state.md#4-proprioceptive-rnn-latch-for-verbs-beyond-the-unit-delay)).
   Because these rows enter Order-0 before Ascent lifts them at round `t + 1`, there is **no extra tick of lag**.
3. **Encoded percepts as conceptual ground:** Sensory Cortex percepts are the Order-0 basis of conceptual activation (`CS`). Attention reads perception through the graph via Attention Cortex, never via a separate raw-percept side-channel.
4. **Filling Attention Cortex (prototype scope — full-graph reach without dense OOM):**
   - Do **not** build a dense `[2V × D_ac]` weight matrix over the full `CS` inventory (which would re-introduce multi-GiB parameters and `LTM` birth witnesses).
   - Combine two full-graph pathways into a compact fixed-width representation (`D_ac ≈ 128–256` dims/slots):
     1. **Canopy + Surprise topographic selection (`O(V)`, zero wide weights):** Score every node in `CS` by local discrepancy (bias/edge-mass residual, TD/BU mismatch, and `(for, against)` conflict, optionally damped by habituation) and gather the top-`K_s` surprising nodes across any order alongside top-`K_c` high-order canopy slots. Surprise naturally pulls Attention downward to whichever order currently needs scrutiny.
     2. **Learned sparse receptive fields (`AttentionRF.Ports`, `K = 8` + wide nursery):** A compact bank of sparse units ranging over all of `CS` so low-surprise but control-critical proprioceptive or conceptual nodes (e.g., `words_left`, `unit_pending`, `motor_fill`, active goals) are surfaced reliably from Tick 1 without dense matrices.
   - **Sparsity boundary (`CS → AC` only):** `K = 8` sparse receptive fields + wide-RF candidates (`Ports` / `SparsePi4`) are required **only** on the wide `CS → AC` input pathway. Downstream Summit heads (`OperatorCritic`, `H` Attention Head(s), `SummitMotor`), `OnlineCredit`, and `LTM` birth witnesses read **only** Attention Cortex (plus `STM`/`MTM` if kept separate) — hundreds of columns instead of `34,730` — and may remain **dense** (`< 0.5 MiB`) unless profiling shows sparsity is still needed.
   - *Open tuning for the prototype:* The exact filling ratio (canopy vs. surprise/bias vs. sparse learned `Ports` slots) and whether `STM`/`MTM` enter Attention Cortex directly are intentionally left lightweight for empirical prototyping.

## 3. Unconditional Summit Outputs, Silence & Local Credit Guardrails

Unifying `attention()`, `look()`, and `act()` into **one unconditional Summit network** turns `look` and `act` from discrete chooser bottlenecks into continuous network outputs that may simply emit zeros:

1. **Graph activation (`H` heads, default `H = 1`):** Each head emits a bipolar conceptual vector plus scalar order — `idea ∈ [-1, 1]^{concept_dim}` (`relu(idea)` drives `for`, `relu(-idea)` drives `against`) and `order ∈ [0, L - 1]`. Emitting `0` leaves the graph unhighlighted (open awareness). During Phase C, Descent `extend()`s activated heads down to Sensory Cortex (`.what` / `.where`), replacing both `Downward` per-order projections (`field_width = 64`) and separate `.where` routing.
   - **Pure spatial saccades:** Order-0 spatial/cursor concepts allow `order ≈ 0` with a `.where`-aligned `idea` to aim the spotlight at unidentified locations without requiring a known `.what` object first.
2. **Language Cortex (`Operator*`):** `OperatorCritic` selects cognitive, `STM`, `MTM`, and control operators (`enqueue`, grammar/tree edits, `bind`, `query`, `imagine`, `done`, `idle`). Because `look` and `act` execute unconditionally as part of Summit, they are removed from the discrete pass-through menu. Both the emitted head(s) and the operation choice roll into Proprioception for round `t + 1`.
3. **Motor Cortex (`act`, non-blocking):** Emits motor strokes/drives directly into `MotorCortex` every round without blocking on physical/external production (retiring duplicate `LookNetwork` and `MotorNetwork` / `SparseMotor` encoders over `SharedEncoding`).

**Key guardrails:**
- **Reflexes + intensional thought preserved:** Because Attention Cortex reads A's **co-emergent (TD/BU) graph**, the Summit Motor head expresses both bottom-up environmental reflexes and top-down intensional thought — symmetric with how `look()`'s expectation incorporates both at Sensory Cortex.
- **Explicit zero-output silence:** Because Motor Cortex is written unconditionally every tick, maintain an explicit silent dead-zone / near-zero cold-start so reading-only ticks emit exact zeros (no canvas scribbling). `unpaintedCharge` still penalizes an entirely silent sentence when speech/action is required.
- **Independent local credit per head:** Share the narrow Attention Cortex input (dense Summit heads over `~200`-dim `AC` cost `< 0.5 MiB` and avoid cold-start port-discovery lag unless profiling shows sparsity is still needed), while preserving separate local update targets for the three heads (**motor loss → Motor head**; **world/control credit → Attention head(s)**; **TD(0) operator credit → Language Cortex**) so operator add/drop invariance stays intact.

## 4. Expected Performance & Memory Gains

Provided steady-state pipelining enforces **`C(t) ≡ A(t + 1)`** (keeping `1×` Ascent + Descent per round), unifying under a single Summit network yields compounding speed and memory wins:

1. **Fewer rounds per sentence (largest `words/s` win):** Retiring pass-through `look` and `act` choices lets reading, speaking, and STM/grammar operations occur on the **same** tick rather than serializing into extra turns.
2. **Single fused static-shape forward pass:** Replaces separate projections and action-mask branching across `AttentionNetwork` (`Downward` + `SparseCritic`), `LookNetwork`, and `MotorNetwork` (`SparseMotor`) with one unconditional static-shape pass that fuses cleanly in MLX and Inductor with zero lane divergence across `B=48`.
3. **Smaller critic menu & narrower bandwidth:** Shrinking `34,730`-column `SharedEncoding` down to `~128–256`-dim Attention Cortex trims `OnlineCredit`, `LTM` birth witnesses, and `mlx_pk` (`~4.5 GiB` → closer to `~3.5 GiB`).

## 5. Staged Rollout & Verification Criteria

| Stage | Scope | Verification Gate |
|---|---|---|
| **1 — Proprioception-only control** | Remove 3-bit `control_phase` (`AttentionNetwork.py:810`) and direct `encoded.proprio` bypass; route `(e_mind, e_world)` and loop flags cleanly through Order-0 Proprioception. | Fresh cold-start loop and `age 1.00` Teacher gates pass without regressions; `0` side-channel reads in `AttentionNetwork`. |
| **2 — Attention Cortex (`AC`) prototype** | Write Canopy + Surprise topographic slots (`O(V)`) plus sparse `AttentionRF.Ports` (`K = 8`) into fixed-width `AC` during Ascent. Narrow `OperatorCritic`, `OnlineCredit`, and `LTM` birth witnesses to `AC` (plus `STM`/`MTM`). Tune filling ratio empirically. | `B=48 S=4` packed Inductor (`2_packed_wff`) passes all 4 bricks cleanly under the `0.35` MPS watermark; `mlx-native` peak drops well below `4.5 GiB` with zero warm rebuilds. |
| **3 — Unconditional Summit network & A/B/C `twoWayPump`** | Unify `Downward`, `LookNetwork`, and `MotorNetwork` into one unconditional Summit network emitting `H` `(idea, order)` head(s) (default `H = 1`), Language Cortex `Operator*` (with `look`/`act` retired from discrete menu), and non-blocking Motor Cortex write (`0 = silence`). Run A/B/C `twoWayPump` with `C(t) ≡ A(t + 1)` and lag-1 error tie-in. | Spatial zoom-in & pure spatial saccade checks pass; reading-only ticks emit exact zero strokes (silence-as-zeros gate); motor drain never blocks cognitive ticks; reflex + intensional `act()` tests pass; `1×` per-round compute verified. |
