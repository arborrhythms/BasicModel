# Raw Dual Motor Cortex: `(text, where)` and `(intensity, where)` from Σ/Π Descent

**Status: Superseded** — Raw byte/intensity stamps (`bin/RawMotor.py`) were retired and replaced on `main` by percept-projected `MotorCortex` (matching the Σ/Π concept/percept type for both text and non-uniform intensity modalities) with `'motor'` planned as a disjoint `.where` modality in `WhereRegistry`. See the [formal specification](../FormalSpec.md) and [round diagram](../diagrams/single_pump_round.svg).

**Date:** 2026-12-30  
**Supersedes (motor projection/decoding):** [`2026-12-29-descent-motor-cortex-and-wff-unroll.md`](2026-12-29-descent-motor-cortex-and-wff-unroll.md) (`MotorDescent.route` / `basis` / `match_points` path; retains end-of-Descent `MotorCortex` height, single-descent WFF unrolling, multi-slot relative truths, and retired `roundReverseRules` dense fallback)  
**Pairs With:** [`2026-12-29-temporal-cognitive-state-stm.md`](2026-12-29-temporal-cognitive-state-stm.md)

---

## 1. Cortical Height & Dual Raw Motor Cortex

`MotorCortex` sits at the **same cortical height as `SensoryCortex`** — directly below `order_zero` Σ and directly above `OutputSpace` — and is composed of **two raw sub-cortices**, each carrying its own `.where` channel unrolled directly by Σ/Π Descent:

```text
               [ Summit: Attention Cortex + CognitiveState (trace, focus) ]
                  ▲                                                    │
                  │  Ascent (Σ/Π forward)                              │  Descent (single-descent WFF unroll
                  │                                                    │   + Σ/Π reverse)
                  │                                                    ▼
[ Sensory Cortex ] ══════════════════ same height ══════════════════ [ Motor Cortex ]
(BasicPercepts)                                                      ├── Text Cortex:      (text_raw, text_where)
      ▲                                                              └── Intensity Cortex: (intensity_raw, intensity_where)
      │                                                                      │
[ PerceptualSpace ]                                                  [ OutputSpace (canvas render) ]
```

| Sub-cortex | Output Pair | Contract |
| --- | --- | --- |
| **Text Cortex** | `(text_raw, text_where)` | 32 normalized byte values and a text placement band. |
| **Intensity Cortex** | `(intensity_raw, intensity_where)` | One scalar and a scene placement band. |

Each band has `WHERE_WIRES` entries. With three axes the full action has
81 values. [RawMotor](../../bin/RawMotor.py) scales UTF-8 targets by
1/255 and counts values above 0.5/255 as active. Rendering multiplies by
255, rounds and clips. The canvas keeps the strongest byte at each position
and computes a pressure-weighted mean at each scene position.

---

## 2. Direct Σ/Π Unrolling (Retiring `MotorDescent.route`, `MotorDescent.basis`, and `MotorCortex.decode`)

The previous `MotorDescent.route` path failed in practice on young `MM_early.xml` students (`brought == 0`) because it routed Summit vectors through a codebook similarity search (`[48, D] @ [D, 8146]`):
- `cb.W` / `cb.lookup_rows` had zero occupied rows before concepts were brought, leaving `s.motor_basis` all zeros.
- Even after populating unnamed `vocabulary` rows in `motor_basis`, `focus` held `(where, when)` in `[128..155]` with zeros in `[0..127]`, while `vocabulary` held `.what` in `[0..127]` with zeros in `[128..155]`, making cosine similarity identically `0.0`.
- Higher-order requests (`order == 1.0`) failed order matching whenever order 1 was unoccupied.

### 2.1 Implemented projection and credit

Order-zero Σ owns `RawMotor.Reverse`. At admission a least-squares fit
initializes the text and scalar weights. The live inverse adds the learned
projection to those weights, applies them to whole terminal codes, and
adds the projection of the lane’s mean order-zero evidence pair. A learned
calibration matrix and bias produce the raw action. Both placement bands
add their own offset to the commanded cursor.

After scoring, the local learning session uses bounded output residuals.
The primary focus teaches `projection` and the mean order-zero evidence
teaches `context`. Emitted stamps teach calibration and bias. An active
supervised lane with no emitted stamp can still teach projection, context
and bias from its first desired action. Targets enter only after execution.

---

## 3. Multiple `act()` Calls, Single-Descent WFF Unrolling, and Multi-Slot Relative Truths

1. **Multiple `act()` calls:**
   - A valid terminal with positive Summit pressure stamps text, intensity or both. A placement alone cannot occupy a slot. Stamps share pressure only if both placements coincide.
   - Non-acting rounds leave both canvases untouched and emit zero feedback.
   - The next Ascent reads the last stroke location and fill fraction. [Proprioception](../../bin/Proprioception.py) also retains 33 clamped payload values from the last occupied slot immediately before the 16 latches. These survive idle rounds and clear on reset or rollover.
2. **Single-descent WFF unrolling (`symbolSpace.reverse`):**
   - One resident clause unrolls in a single pass. The validity mask has shape `[B, K_unroll]`, with one position for atomic execution or two when composition is enabled. An atom then uses only the first position.
   - Each valid constituent descends through `conceptualSpace.reverse` / `order_zero` Σ directly into `(text_raw, text_where)` and/or `(intensity_raw, intensity_where)`.
3. **Multi-slot relative truths:**
   - Relations spanning multiple STM slots (`τ` in `CognitiveState.trace` / `focus`, e.g. `R1(S0, R2(S1, S2))`) execute **one descent per STM-resident relation/clause**, with Summit advancing/activating the next linked STM slot (`activate(τ)`) between descents.
4. **`recall()`ed ideas:**
   - A `recall()`ed idea with zero `PERCEPTS` IDs descends through the exact same Σ/Π reverse path directly into raw `(text_raw, text_where)` / `(intensity_raw, intensity_where)`.

---

## 4. Performance, Opacity & Verification Guardrails

### 4.1 Hard Guardrails
- **Static bounded shapes:** All Text Cortex, Intensity Cortex, `where`, and `K_unroll` shapes are static inside the compiled scan (`0` warm program / MLX rebuilds).
- **Preserve frontier speed wins:** Keep `FrontierValues` compact `(SOURCES, GAINS)` storage, factorized `FrontierValues.swap_node`, empty-opening skip (`9e5e1b0301`), and unconditional retirement of the `roundReverseRules` dense fallback.
- **Full concept opacity:** Zero coordinate slicing/indexing into concept vectors outside `.where` on reconstruction.
- **Disabled ops stay disabled:** `remember` and `forget` remain in `OperatorControl.DISABLED_TREE_OPERATORS`.
- **No architectural bypasses:** No codebook nearest-neighbor motor lookup (`MotorDescent.route` / `match_points`), no percept-ID shortcuts, and no coupling `MotorCortex` action size to full `OutputSpace` dimensions.

### 4.2 Throughput & Parity Targets
- Idle live GPU `make speed_gate`: **`STEADY >= 300 w/s`** (target: beat `317.19 w/s`, `mlx_peak_mib <= 4014 MiB` once `MotorDescent.route`'s `[48, D] @ [D, 8146]` matmul is removed; always report the 4-line warm B1–B9 mean breakdown from `rows[-9:]`).
- Exact sequential tick parity: `BASICMODEL_DEVICE=cpu PYTHONPATH=bin:test .venv/bin/python3 test/check_ring_parity.py --engine scan-cpu --out /tmp/ring-parity-scan-cpu` → `Exact sequential tick parity 2 bricks`.

### 4.3 Required Test Coverage
1. **Raw `(text, where)` unroll:** Unrolls directly from Σ/Π Descent onto `(text_raw, text_where)` with zero calls to `MotorDescent.route`, `match_points`, or `BasicPercepts` decoding.
2. **Raw `(intensity, where)` unroll:** Unrolls a scalar action directly onto `(intensity_raw, intensity_where)` without `basic.felt(atoms)` or coupling action width to full `OutputSpace` size.
3. **Multiple `act()` accumulation:** Multiple `act()` calls stamp distinct `(text_raw, text_where)` words and `(intensity_raw, intensity_where)` patches onto the accumulating output canvas in order.
4. **Single-descent WFF unroll, multi-slot relative truth, and young `MM_early.xml` student:** Verify single-descent unroll of a composed clause, two successive descents for a 2-slot relative truth, and non-empty motor output on an `MM_early.xml` student with `brought == 0`.

5. [Motor credit and persistence](../../test/test_raw_motor.py) cover an untranscribed focus, normalized text and motor feedback through canvas reset.

### 4.4 Related documentation

- [Architecture](../Architecture.md) locates the three cortices.
- [STM](../STM.md) describes temporal slots and linked clauses.
- [Spaces](../Spaces.md) describes the two output canvases.
- [Attention](../Attention.md) distinguishes Summit intent from motor commit.
- [Project status](../../todo.md) records the resolution of the empty-basis issue.
