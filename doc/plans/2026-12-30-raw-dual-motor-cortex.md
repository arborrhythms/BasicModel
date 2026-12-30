# Raw Dual Motor Cortex: `(text, where)` and `(intensity, where)` from Σ/Π Descent

**Status:** Spec (ready for implementation on `codex/raw-dual-motor-cortex`)  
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
| **Text Cortex** | `(text_raw, text_where)` | Raw unrolled word/character action buffer + `WHERE_WIRES` text-canvas placement. **Not** a `BasicPercept`, **not** a concept ID, **not** sized to the whole document. |
| **Intensity Cortex** | `(intensity_raw, intensity_where)` | Raw unrolled pixel-group / scalar intensity action buffer + `WHERE_WIRES` spatial/intensity-canvas placement. **Not** a `BasicPercept`, **not** tied to full `OutputSpace` size. |

Both sub-cortices hold **action-sized** raw values (at least one word for Text Cortex, or a group of pixels / scalar for Intensity Cortex). Multiple `act()` calls accumulate successive `(text_raw, text_where)` words and `(intensity_raw, intensity_where)` patches onto `OutputSpace`'s canvas.

---

## 2. Direct Σ/Π Unrolling (Retiring `MotorDescent.route`, `MotorDescent.basis`, and `MotorCortex.decode`)

The previous `MotorDescent.route` path failed in practice on young `MM_early.xml` students (`brought == 0`) because it routed Summit vectors through a codebook similarity search (`[48, D] @ [D, 8146]`):
- `cb.W` / `cb.lookup_rows` had zero occupied rows before concepts were brought, leaving `s.motor_basis` all zeros.
- Even after populating unnamed `vocabulary` rows in `motor_basis`, `focus` held `(where, when)` in `[128..155]` with zeros in `[0..127]`, while `vocabulary` held `.what` in `[0..127]` with zeros in `[128..155]`, making cosine similarity identically `0.0`.
- Higher-order requests (`order == 1.0`) failed order matching whenever order 1 was unoccupied.

Replacing codebook routing with direct Σ/Π unrolling onto two raw sub-cortices eliminates all three failure modes and the per-tick `[48, D] @ [D, 8146]` matmul:

1. **Direct reverse projections on `order_zero` Σ:**
   - `order_zero` Σ owns direct reverse output heads/weights onto `(text_raw, text_where)` and `(intensity_raw, intensity_where)` (learned via local credit/Hebbian updates from output targets, symmetric to sensory input weights).
   - No `BasicPercepts` lookup, no `match_points`, no `basic.felt(atoms)`, and no nearest-concept search occurs on the live motor path.
2. **Retire from live motor path:**
   - `MotorDescent.route`
   - `MotorDescent.basis`
   - `MotorCortex.decode` / `match_points` (and `_spelling_inventory` / `FieldReverse.py` motor decoding shortcut once raw Text Cortex renders directly)
3. **Clean `OutputSpace` boundary:**
   - `OutputSpace` simply renders the accumulated raw text canvas (`(text_raw, text_where)` stamps) and raw intensity canvas (`(intensity_raw, intensity_where)` stamps), gated by Summit's motor pressure.
   - Because `.where` is its own dedicated raw output channel alongside `text_raw` and `intensity_raw` (never mixed into a codebook similarity search), adding `.where` **does not** reintroduce any of the problems from `MotorDescent.route`.

> **Optional same-modality bootstrap:** Weight initialization (only) may seed Text Cortex's byte/character projection from existing `basic_percepts` tables if useful for early echo speed, as long as live inference and learning operate strictly on the raw `(text_raw, text_where)` and `(intensity_raw, intensity_where)` projections with zero percept lookups or `match_points`.

---

## 3. Multiple `act()` Calls, Single-Descent WFF Unrolling, and Multi-Slot Relative Truths

1. **Multiple `act()` calls:**
   - Each executed `act()` stamps its raw `(text_raw, text_where)` word and/or `(intensity_raw, intensity_where)` pixel-group/scalar onto the accumulating motor canvas, gated by Summit's `act` pressure (`acting_now * writing`).
   - Non-acting rounds leave both canvases untouched and emit zero feedback.
   - `Proprioception.last_stroke` records the last emitted `where` / fill fraction for the next Ascent.
2. **Single-descent WFF unrolling (`symbolSpace.reverse`):**
   - One STM-resident clause or WFF unrolls inside a single `symbolSpace.reverse` pass into a static bounded sequence of ordered constituents `[B, K_unroll]` (branchless, no dynamic Python loops inside scan; atomic 1-word output is `K = 1`).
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
2. **Raw `(intensity, where)` unroll:** Unrolls a pixel-group / scalar action directly onto `(intensity_raw, intensity_where)` without `basic.felt(atoms)` or coupling action width to full `OutputSpace` size.
3. **Multiple `act()` accumulation:** Multiple `act()` calls stamp distinct `(text_raw, text_where)` words and `(intensity_raw, intensity_where)` patches onto the accumulating output canvas in order.
4. **Single-descent WFF unroll, multi-slot relative truth, and young `MM_early.xml` student:** Verify single-descent unroll of a composed clause, two successive descents for a 2-slot relative truth, and non-empty motor output on an `MM_early.xml` student with `brought == 0`.

### 4.4 Documentation Update Checklist
Update these documents alongside the implementation PR:
- `doc/Architecture.md` — show dual raw `MotorCortex`: `(text_raw, text_where)` + `(intensity_raw, intensity_where)` at `SensoryCortex` height above `OutputSpace`.
- `doc/STM.md` — reflect direct Σ/Π unrolling onto dual raw motor sub-cortices (no `MotorDescent.route` / `basis`).
- `doc/Spaces.md` — document independent `OutputSpace` canvas rendering from raw `(text, where)` and `(intensity, where)` actions.
- `doc/Attention.md` — update Summit motor intent / pressure contract for dual raw motor canvases and `last_stroke`.
- `todo.md` — close the `MotorDescent.route` / `s1_activate` zero-basis issue and cross-link this spec.
