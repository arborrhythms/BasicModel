# Attention Cortex, Unified Attention Head & Three-Cortex Descent (Item 1.0)

Status: **Approved design spec (2026-12-22).** Synthesizes Alec's Attention and three-cortex rulings on top of [FormalSpec](../FormalSpec.md), [ModelLoop](../ModelLoop.md), [stateEquation](../stateEquation.md), [Attention on Cognitive State](2026-12-20-attention-on-cognitive-state.md), [Two-Way Pump & STM Roots](2026-12-20-two-way-pump-and-stm-roots.md), and [Online Critic & Zero-Tape Credit](2026-12-21-online-critic-zero-tape-and-full-bandwidth.md). Linked under **Item 1.0** pending sign-off of the remaining Metal gates ([Testing](../Testing.md)).

## 1. Three-Cortex Symmetry

The cognitive pump coordinates three bounded cortices around the Conceptual State (`CS`) and the temporary memory stores (`STM`, `MTM`):

- **Sensory Cortex (`PS`):** Bounded input buffer (`≤ 64` located occurrences per lane) combining world observations with Descent's `Look` expectation. Read by **Ascent**.
- **Attention Cortex (`AC`):** Fixed-width up-front narrowing layer written by **Ascent** from the full Conceptual State (`CS`, including paired `(for, against)` lanes, bias/edge-mass residual, and surprise). Read by **Attention / Descent**.
- **Motor Cortex (`MC`):** Non-blocking accumulating output stroke canvas written by **Descent** (`Act`). Physical/external output drains asynchronously from `MC` without blocking cognitive pumps; completed stroke location, strength, and canvas fill return on the next round via **Proprioception**.

```text
World + Proprioception ──► Sensory Cortex ──► [ Ascent ] ──► Attention Cortex
                               ▲                                    │
                               │ (Look: expectation)                ▼
                         [ Descent ] ◄─────────────────── Attention (+ STM, MTM)
                               │
                               ├──► Operator* (STM / MTM edits)
                               └──► Motor Cortex ──(non-blocking drain)──► World
                                         │
                                         └──► Proprioception (round t + 1)
```

Because **Ascent** writes exclusively to **Attention Cortex** and **Descent** writes exclusively to **Sensory Cortex** and **Motor Cortex**, the two passes have disjoint write targets and can execute in parallel from tick `t ≥ 1`.

## 2. Inputs to Attention — Strictly `{Attention Cortex (Graph), STM, MTM}`

Attention reads **exactly three structures** — the graph (narrowed through **Attention Cortex**), **STM**, and **MTM** — with no side-channel bypasses:

1. **Remove 3-bit `control_phase`:** Retire the hardcoded `control_phase` side-channel appended to the critic input at [AttentionNetwork.py:810](../../bin/AttentionNetwork.py#L810) (`unread / pending / painted`). Those exact signals already belong to `Proprioception` (`words_left`, `unit_pending`, `motor_fill`).
2. **Proprioception as a true Order-0 modality:** Retire `AttentionNetwork`'s direct `encoded.proprio` bypass. [Proprioception.py](../../bin/Proprioception.py) already seats `256` rows into Order-0 `Σ`; at **Rollover**, Proprioception records:
   - the previous round's emitted Attention outputs (`last_op`, unified `(idea, order)` head replacing opaque `focus_seats`),
   - motor feedback (last stroke `.where`, emitted strength, `motor_room`, `motor_fill`),
   - loop state (`LOOP_ROWS`: `did_not_run`, `words_left`, `unit_pending`, `motor_room`),
   - pump clock `now`,
   - global discrepancy scalars `(e_mind, e_world)` ([stateEquation](../stateEquation.md)), and
   - the `LATCH_ROWS` internal proprioceptive RNN state ([Attention on Cognitive State](2026-12-20-attention-on-cognitive-state.md#4-proprioceptive-rnn-latch-for-verbs-beyond-the-unit-delay)).
   Because these rows enter Order-0 before Ascent lifts them at round `t + 1`, there is **no extra tick of lag**.
3. **Encoded percepts as conceptual ground:** Sensory Cortex percepts are the Order-0 basis of conceptual activation (`CS`). Attention reads perception through the graph via Attention Cortex, never via a separate raw-percept side-channel.
4. **Attention Cortex narrowing (full-graph reach without dense OOM):**
   - Do **not** build a dense `[2V × D_ac]` weight matrix over the full `CS` inventory (which would re-introduce multi-GiB parameters and `LTM` birth witnesses).
   - Combine two full-graph pathways into a compact fixed-width representation (`D_ac ≈ 128–256` dims/slots):
     1. **Canopy + Surprise topographic selection (`O(V)`, zero wide weights):** Score every node in `CS` by local discrepancy (bias/edge-mass residual, bottom-up/top-down mismatch, and `(for, against)` conflict, optionally damped by habituation) and gather the top-`K_s` surprising nodes across any order alongside top-`K_c` high-order canopy slots. Surprise naturally pulls Attention downward to whichever order currently needs scrutiny.
     2. **Learned sparse receptive fields (`AttentionRF.Ports`, `K = 8` + wide nursery):** A compact bank of sparse units ranging over all of `CS` so low-surprise but control-critical proprioceptive or conceptual nodes (e.g., `words_left`, `unit_pending`, `motor_fill`, active goals) are surfaced reliably from Tick 1 without dense matrices.
   - Downstream `OperatorCritic`, `OnlineCredit`, and `LTM` birth witnesses read **only** `{Attention Cortex, STM, MTM}` — hundreds of columns instead of `34,730`.

## 3. Outputs of Attention — Folded into Unified Descent

Today's loop splits Attention before and after `act`/edits and duplicates encoders in `LookNetwork` and `MotorNetwork`. Folding Attention into **Descent** yields three clean outputs operating on prepared cortices:

1. **Unified Attention Head (`Look`):** Replace both `Downward` per-order projections (`field_width = 64`) and separate `.where` routing with a single bipolar conceptual vector plus a scalar order:
   - `idea ∈ [-1, 1]^{concept_dim}` (`relu(idea)` drives `for`, `relu(-idea)` drives `against`) and `order ∈ [0, L - 1]` — `concept_dim + 1` scalars total.
   - Descending `(idea, order)` through `CS` produces both `.what` and `.where` activations in Sensory Cortex: high `order` gives a broad canopy spotlight; low `order` zooms in tightly.
   - For pure spatial saccades toward an unidentified location (e.g., "next word to the right"), Order 0 carries explicit spatial/cursor concepts so `order ≈ 0` with a `.where`-aligned `idea` aims the spotlight without requiring a known `.what` object first.
2. **Non-blocking Motor Cortex write (`Act`):** Descent writes prepared strokes/drives directly into `MotorCortex` without blocking cognitive rounds on external/physical production (unifying/retiring duplicate `SparseMotor` encoders over `SharedEncoding`). The explicit zero-output silence boundary remains mandatory: silence is outputting zeros (`unpaintedCharge` governs untouched vs. active attempts), with no involuntary scribbling on reading-only ticks.
3. **Operator selection (`Operator*`):** `OperatorCritic` selects STM, MTM, cognitive, and external operators (`enqueue`, grammar/tree edits, `bind`, `query`, `imagine`, `act` commit/gate, `done`) over the prepared sensory and motor cortices.

## 4. Three-Stage Cognitive Round & Parallel Ascent / Descent

See [single_pump_round.svg](../diagrams/single_pump_round.svg):

1. **Ascent** *(Perception / Conception / Symbolization)* — Bottom-up reading/stimulus phase (cognition). Sensory Cortex percepts and Order-0 Proprioception lift via `Π` and `Σ` through `CS`, writing narrowed state and surprise into **Attention Cortex**.
2. **Descent** *(Attention: Look, Act, Operator\*)* — Top-down writing/response phase (imagination). Reads `{Attention Cortex, STM, MTM}`; descends `Look: (idea, order)` through `CS` to Sensory Cortex (`.what` / `.where` expectation); writes non-blockingly to **Motor Cortex** (`Act`); executes `Operator*` edits on `STM` / `MTM` using the prepared cortices.
3. **Rollover** *(Proprioception & reset)* — Writes Attention outputs (`last_op`, `(idea, order)`, motor feedback) into Proprioception for round `t + 1`, seals completed output, and resets only finished lanes.

**Parallelism & Open-Awareness Opening:**
- From tick `t ≥ 1`, **Ascent** (cognition / reading) and **Descent** (imagination / writing) proceed in parallel with disjoint output buffers, meeting through `combine_top_down` ([stateEquation](../stateEquation.md)).
- On **Tick 0 (Opening)**, Descent holds **open awareness** (`O = (1, 1)`, `α_mind = 0`) so initial perception is never over-constrained before evidence has entered `CS`.

## 5. Staged Rollout & Verification Criteria

| Stage | Scope | Verification Gate |
|---|---|---|
| **1 — Proprioception-only control** | Remove 3-bit `control_phase` (`AttentionNetwork.py:810`) and direct `encoded.proprio` bypass; add `(e_mind, e_world)` and loop flags cleanly through Order-0 Proprioception. | Fresh cold-start loop and `age 1.00` Teacher gates pass without regressions; `0` side-channel reads in `AttentionNetwork`. |
| **2 — Attention Cortex (`AC`)** | Write Canopy + Surprise topographic slots (`O(V)`) plus sparse `AttentionRF.Ports` (`K = 8`) into fixed-width `AC` during Ascent. Narrow `OperatorCritic`, `OnlineCredit`, and `LTM` birth witnesses to `{AC, STM, MTM}`. | `B=48 S=4` packed Inductor (`2_packed_wff`) passes all 4 bricks cleanly under the `0.35` MPS watermark; `mlx-native` peak drops well below `4.5 GiB` with zero warm rebuilds. |
| **3 — Unified head & non-blocking `MotorCortex`** | Replace `Downward` + separate `.where` routing with `(idea, order)` (`concept_dim + 1` scalars); fold non-blocking `Act` writes into Descent; retire duplicate `SparseMotor` encoder. | Spatial zoom-in and pure spatial saccade checks pass; reading-only ticks emit exact zero strokes (silence-as-zeros gate); motor drain never blocks cognitive ticks. |
