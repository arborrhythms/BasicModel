# Attention Cortex, Clean `attention()` / `look()` / `act()` Partition & Three-Cortex Descent (Item 1.0)

Status: **Approved design spec (2026-12-22).** Synthesizes Alec's Attention and three-cortex rulings on top of [FormalSpec](../FormalSpec.md), [ModelLoop](../ModelLoop.md), [stateEquation](../stateEquation.md), [Attention on Cognitive State](2026-12-20-attention-on-cognitive-state.md), [Two-Way Pump & STM Roots](2026-12-20-two-way-pump-and-stm-roots.md), and [Online Critic & Zero-Tape Credit](2026-12-21-online-critic-zero-tape-and-full-bandwidth.md). Linked under **Item 1.0** pending sign-off of the remaining Metal gates ([Testing](../Testing.md)).

## 1. Core Partition & Three-Cortex Symmetry

The cognitive pump has a clean partition with **zero** direct bypass from Attention into Sensory Cortex or Motor Cortex:

- **`attention()`** highlights **the graph (`CS`)** via `H` attention heads (default `H = 1`, each `(idea, order)`) and emits the operation choice to **Language Cortex** (`Operator*`).
- **`look()`** highlights **input (`Sensory Cortex / PS`)**: the downward projection of current cognitive contents (`CS`) into Sensory Cortex — *what we expect in virtue of our current cognitive contents* (producing `.what` and `.where`).
- **`act()`** highlights **motor output (`Motor Cortex / MC`)**: the **outward** projection of highlighted cognitive contents from the **co-emergent (TD/BU) graph** into Motor Cortex — *what we do in virtue of our current cognitive contents* — executed **after** Ascent and Descent meet (no descent of its own). Operating on the co-emergent `z(I, O)` graph allows `act()` to express **both** reflexes from the environment (bottom-up) and intensional thought (top-down), symmetric with how `look()` incorporates both at Sensory Cortex. (Non-blocking stroke writes; physical production drains asynchronously; zero drive = silence.)

The three bounded cortices sit symmetrically around `CS` and the temporary memory stores (`STM`, `MTM`):

- **Sensory Cortex (`PS`):** Bounded input buffer (`≤ 64` located occurrences per lane) combining world observations with `look()`'s downward projection from `CS`. Read by **Ascent**.
- **Attention Cortex (`AC`):** Fixed-width up-front narrowing layer written by **Ascent** from the full Conceptual State (`CS`, including paired `(for, against)` lanes, bias/edge-mass residual, and surprise). Read by **`attention()`**.
- **Motor Cortex (`MC`):** Non-blocking accumulating output stroke canvas written by `act()`'s **outward** projection of the co-emergent (TD/BU) graph (`CS → MC`) after Ascent and Descent meet. External output drains asynchronously from `MC` without blocking cognitive pumps; completed stroke location, strength, and canvas fill return on the next round via **Proprioception**.

```text
World + Proprioception ──► Sensory Cortex ──► [ Ascent ] ──► Attention Cortex
                               ▲                                    │
                               │ look() (CS → PS)                   ▼
                          [ CS (Graph) ] ◄── attention() heads ── Attention (+ STM, MTM)
                               │                                    │
                               │ act() (outward TD/BU CS → MC,      ├──► Language Cortex (Operator*)
                               ▼        non-blocking, after meet)   │
                          Motor Cortex ──(async drain)──► World     │
                               │                                    │
                               └──────► Proprioception (t + 1) ◄────┘
                                        (heads, op choice, stroke)
```

Because **Ascent** writes exclusively to **Attention Cortex** and **Descent** writes exclusively to **Sensory Cortex** (`look()`), **Motor Cortex** (`act()`), and **Language Cortex** (`Operator*`), the two passes have disjoint write targets and can execute in parallel from tick `t ≥ 1`.

## 2. Input to `attention()` — Attention Cortex (Prototype Scope)

The input to `attention()` is **Attention Cortex** (narrowed `CS` with bias/surprise and sparse learned `Ports`, with `STM`/`MTM` either folded into Attention Cortex or read alongside it), with no side-channel bypasses:

1. **Remove 3-bit `control_phase`:** Retire the hardcoded `control_phase` side-channel appended to the critic input at [AttentionNetwork.py:810](../../bin/AttentionNetwork.py#L810) (`unread / pending / painted`). Those exact signals already belong to `Proprioception` (`words_left`, `unit_pending`, `motor_fill`).
2. **Proprioception as a true Order-0 modality:** Retire `AttentionNetwork`'s direct `encoded.proprio` bypass. [Proprioception.py](../../bin/Proprioception.py) already seats `256` rows into Order-0 `Σ`; at **Rollover**, Proprioception records:
   - the previous round's `attention()` outputs: the `H` emitted `(idea, order)` head(s) (replacing opaque `focus_seats`) and the **Language Cortex** operation choice (`last_op`),
   - motor feedback from `MC` (last stroke `.where`, emitted strength, `motor_room`, `motor_fill`),
   - loop state (`LOOP_ROWS`: `did_not_run`, `words_left`, `unit_pending`, `motor_room`),
   - pump clock `now`,
   - global discrepancy scalars `(e_mind, e_world)` ([stateEquation](../stateEquation.md)), and
   - the `LATCH_ROWS` internal proprioceptive RNN state ([Attention on Cognitive State](2026-12-20-attention-on-cognitive-state.md#4-proprioceptive-rnn-latch-for-verbs-beyond-the-unit-delay)).
   Because these rows enter Order-0 before Ascent lifts them at round `t + 1`, there is **no extra tick of lag**.
3. **Encoded percepts as conceptual ground:** Sensory Cortex percepts are the Order-0 basis of conceptual activation (`CS`). `attention()` reads perception through the graph via Attention Cortex, never via a separate raw-percept side-channel.
4. **Filling Attention Cortex (prototype scope — full-graph reach without dense OOM):**
   - Do **not** build a dense `[2V × D_ac]` weight matrix over the full `CS` inventory (which would re-introduce multi-GiB parameters and `LTM` birth witnesses).
   - Combine two full-graph pathways into a compact fixed-width representation (`D_ac ≈ 128–256` dims/slots):
     1. **Canopy + Surprise topographic selection (`O(V)`, zero wide weights):** Score every node in `CS` by local discrepancy (bias/edge-mass residual, bottom-up/top-down mismatch, and `(for, against)` conflict, optionally damped by habituation) and gather the top-`K_s` surprising nodes across any order alongside top-`K_c` high-order canopy slots. Surprise naturally pulls Attention downward to whichever order currently needs scrutiny.
     2. **Learned sparse receptive fields (`AttentionRF.Ports`, `K = 8` + wide nursery):** A compact bank of sparse units ranging over all of `CS` so low-surprise but control-critical proprioceptive or conceptual nodes (e.g., `words_left`, `unit_pending`, `motor_fill`, active goals) are surfaced reliably from Tick 1 without dense matrices.
   - Downstream `OperatorCritic`, `OnlineCredit`, and `LTM` birth witnesses read **only** Attention Cortex (plus `STM`/`MTM` if kept separate) — hundreds of columns instead of `34,730`.
   - *Open tuning for the prototype:* The exact filling policy for Attention Cortex — the ratio of canopy vs. surprise/bias vs. learned sparse `Ports` slots, and whether `STM`/`MTM` enter Attention Cortex directly — is intentionally left lightweight for empirical prototyping.

## 3. Outputs of `attention()`, `look()`, and `act()`

Each operation has one sharply defined output interface:

1. **`attention()` → Graph Activation (`H` heads) + Language Cortex (`Operator*`):**
   - **Attention heads (`H ≥ 1`, default `H = 1`):** Each head emits a bipolar conceptual vector plus scalar order:
     - `idea ∈ [-1, 1]^{concept_dim}` (`relu(idea)` drives `for`, `relu(-idea)` drives `against`) and `order ∈ [0, L - 1]` — `concept_dim + 1` scalars per head.
     - Highlights `CS` directly, replacing both `Downward` per-order projections (`field_width = 64`) and separate `.where` routing. High `order` produces a broad canopy spotlight; low `order` zooms in tightly.
     - Pure spatial saccades toward an unidentified location (e.g., "next word to the right") are supported by Order-0 spatial/cursor concepts so `order ≈ 0` with a `.where`-aligned `idea` aims the spotlight without requiring a known `.what` object first.
   - **Language Cortex (`Operator*`):** `OperatorCritic` emits the discrete operation choice (`enqueue`, grammar/tree edits, `bind`, `query`, `imagine`, `done`, etc.). Both the emitted head(s) and the operation choice are placed into Proprioception at Rollover for round `t + 1`.
2. **`look()` → Sensory Cortex (`CS → PS`):**
   - Projects current highlighted cognitive contents (`CS`) downward into Sensory Cortex, producing `.what` and `.where` expectations (*what we expect in virtue of our current cognitive contents*).
3. **`act()` → Motor Cortex (outward TD/BU `CS → MC`, non-blocking, after Ascent and Descent meet):**
   - Projects the highlighted cognitive contents of the **co-emergent (TD/BU) graph** outward into Motor Cortex (*what we do in virtue of our current cognitive contents*) — with **no descent of its own**.
   - Taking place **after** Ascent and Descent meet lets `act()` express both environmental reflexes (bottom-up) and intensional thought (top-down), symmetric with how `look()` incorporates both at Sensory Cortex.
   - Writes prepared strokes/drives non-blockingly while physical output drains asynchronously (retiring duplicate `SparseMotor` encoders over `SharedEncoding`). Silence remains explicit: zero drive outputs zeros (`unpaintedCharge` governs untouched vs. active attempts), with no involuntary scribbling on reading-only ticks.

## 4. Three-Stage Cognitive Round & Parallel Ascent / Descent

See [single_pump_round.svg](../diagrams/single_pump_round.svg):

1. **Ascent** *(Perception / Conception / Symbolization)* — Bottom-up reading/stimulus phase (cognition). Sensory Cortex percepts and Order-0 Proprioception lift via `Π` and `Σ` through `CS`, writing narrowed state and surprise into **Attention Cortex**.
2. **Descent** *(Attention: `attention()`, `look()`, `act()`, `Operator*`)* — Top-down writing/response phase (imagination).
   - `attention()` reads **Attention Cortex** (plus `STM`/`MTM`), highlights `CS` via `H` `(idea, order)` head(s), and emits the **Language Cortex** operation choice (`Operator*` edits on `STM`/`MTM`).
   - `look()` projects current `CS` downward to **Sensory Cortex** (`.what` / `.where` expectation).
   - `act()` projects the **co-emergent (TD/BU) graph** outward non-blockingly to **Motor Cortex** **after** Ascent and Descent meet (no descent of its own; reflexes + intensional thought).
3. **Rollover** *(Proprioception & reset)* — Writes `attention()` outputs (`H` heads, Language Cortex op choice) and motor feedback into Proprioception for round `t + 1`, seals completed output, and resets only finished lanes.

**Parallelism & Open-Awareness Opening:**
- From tick `t ≥ 1`, **Ascent** (cognition / reading) and **Descent** (imagination / writing) proceed in parallel with disjoint output buffers, meeting through `combine_top_down` ([stateEquation](../stateEquation.md)).
- On **Tick 0 (Opening)**, Descent holds **open awareness** (`O = (1, 1)`, `α_mind = 0`) so initial perception is never over-constrained before evidence has entered `CS`.

## 5. Staged Rollout & Verification Criteria

| Stage | Scope | Verification Gate |
|---|---|---|
| **1 — Proprioception-only control** | Remove 3-bit `control_phase` (`AttentionNetwork.py:810`) and direct `encoded.proprio` bypass; add `(e_mind, e_world)` and loop flags cleanly through Order-0 Proprioception. | Fresh cold-start loop and `age 1.00` Teacher gates pass without regressions; `0` side-channel reads in `AttentionNetwork`. |
| **2 — Attention Cortex (`AC`) prototype** | Write Canopy + Surprise topographic slots (`O(V)`) plus sparse `AttentionRF.Ports` (`K = 8`) into fixed-width `AC` during Ascent. Narrow `OperatorCritic`, `OnlineCredit`, and `LTM` birth witnesses to `AC` (plus `STM`/`MTM`). Tune filling ratio empirically. | `B=48 S=4` packed Inductor (`2_packed_wff`) passes all 4 bricks cleanly under the `0.35` MPS watermark; `mlx-native` peak drops well below `4.5 GiB` with zero warm rebuilds. |
| **3 — Clean `attention()` / `look()` / `act()` partition** | Replace `Downward` + separate `.where` routing with `H` `(idea, order)` head(s) (default `H = 1`) on `CS` + Language Cortex op choice; implement `look()` (`CS → PS`) and post-meet non-blocking outward `act()` (co-emergent TD/BU `CS → MC`); retire duplicate `SparseMotor` encoder. | Spatial zoom-in and pure spatial saccade checks pass; reading-only ticks emit exact zero strokes (silence-as-zeros gate); motor drain never blocks cognitive ticks; reflex + intensional `act()` tests pass. |
