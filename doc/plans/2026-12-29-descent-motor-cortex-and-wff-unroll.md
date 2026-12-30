# Descent-Positioned `MotorCortex`, Single-Descent WFF Unrolling, and `roundReverseRules` Retirement

**Status:** Spec (ready for implementation on `codex/descent-motor-cortex-and-wff-unroll`)  
**Date:** 2026-12-29  
**Supersedes (MotorCortex placement):** [`2026-12-29-opaque-motor-cortex-and-summit-heads.md`](2026-12-29-opaque-motor-cortex-and-summit-heads.md) (retains opaque post-symbolic `MotorCortex` strokes and `N` `SummitHeads`; relocates stroke execution from end of Summit to end of Descent)  
**Pairs With:** [`2026-12-29-temporal-cognitive-state-stm.md`](2026-12-29-temporal-cognitive-state-stm.md)

---

## 1. Cortical Height & Cycle Symmetry

The architecture has **three cortices** and one live conscious state (`CognitiveState`, not a fourth cortex):

| Component | Height | Role & Contract |
| --- | --- | --- |
| **Sensory Cortex** (`SensoryCortex` / `BasicPercepts`) | Bottom of Σ/Π graph (directly above `PerceptualSpace`) | Graph-only; receives basic percepts from `PartSpace` / `WholeSpace` and populates the bottom vertices of `CognitiveState.trace[:, 0]`. |
| **Motor Cortex** (`MotorCortex`) | **Same cortical height as Sensory Cortex** (directly above `OutputSpace` / canvas) | Receives **descended, post-symbolic** order-0 activations after syntactic unrolling and Σ/Π reverse, gated by Summit's motor intent (`act`, `where`, pressure). No syntax tree, no `PERCEPTS` IDs, no pixel micromanagement. |
| **Attention Cortex** (`Cortex` / `AttentionRF`) | Top of Σ/Π graph (dual to Sensory Cortex) | Graph-only; folded from the stable Σ/Π graph and ready at the start of Summit. |
| **`CognitiveState`** | Conscious-side live state across the fixed graph | Paired temporal ring: `trace : [B, T, V, 2]` (extensional activations) + `focus : [B, T, H, D + 1]` (internal & external points of concentration), default `T = 8`. |

This matches human neuroanatomy: Primary Sensory Cortex (S1/V1/A1) and Primary Motor Cortex (M1) sit at the **same cortical height** across the central sulcus, above subcortical/peripheral transduction (`PerceptualSpace`) and brainstem/spinal motor synergies (`OutputSpace` / canvas renderer).

```text
               [ Summit: Attention Cortex + CognitiveState (trace, focus) ]
                  ▲                                                    │
                  │  Ascent                                            │  Descent
                  │  (Σ/Π forward +                                    │  (single-descent WFF unroll
                  │   forward parse)                                   │   + Σ/Π reverse)
                  │                                                    ▼
[ Sensory Cortex ] ══════════════════ same height ══════════════════ [ Motor Cortex ]
(BasicPercepts /                                                      (post-symbolic motor
 bottom of Σ/Π)                                                        primitives / strokes)
      ▲                                                                      │
      │  PartSpace / WholeSpace                                              │  OutputSpace / canvas
[ PerceptualSpace (Input) ]                                           [ PerceptualSpace (Output) ]
```

Subjective cycle per round:

```text
PerceptualSpace (Input)
  → SensoryCortex
  → Ascent (Σ/Π forward + forward parse into ParseFrontier provenance)
  → Summit (Attention reads AttentionCortex + CognitiveState (trace, focus);
            emits motor INTENT + top-down SummitHeads)
  → Descent (symbolSpace.reverse single-descent WFF unroll
             → conceptualSpace.reverse Σ/Π reverse down to order-0)
  → MotorCortex (paints opaque post-symbolic stroke(s) gated by Summit intent)
  → PerceptualSpace / OutputSpace (canvas rendering)
```

---

## 2. Single-Descent WFF Syntactic Unrolling & Multi-Slot Relative Truths

Previously, calling `GraphPump.act` immediately at the end of Summit (`bin/SentenceAttends.py:1907`) before `self.model.reverse(command, field=None)` (`bin/SentenceAttends.py:2232`) bypassed both syntactic unrolling and Σ/Π graph descent. That worked only for atomic single-word outputs (`"Felix"`, `"self"`, `"1"`), not for composed intensions or multi-word clauses.

### 2.1 One WFF / Clause → One Descent

- Inside `symbolSpace.reverse(tick)` (`bin/GraphPump.py:imagine` → `model.symbolSpace.reverse`), a focused STM-resident WFF or clause intension unrolls syntactically in a **single descent pass** into a fixed-capacity ordered sequence of constituent concept/symbol activations:
  - Fixed static capacity `K_unroll` (branchless, compile-safe, no dynamic Python loops inside the scan).
  - Unrolling uses the grammar layers' `.reverse()` operators (`bin/Language.py`) over the focused intension, producing ordered constituents from oldest/leftmost to newest/rightmost (with a boolean validity mask `[B, K_unroll]` so unused slots contribute zero mass).
  - **Atomic base case (`K = 1`):** A single-word output (such as `"Felix"` or a `recall()`ed atomic idea) occupies slot `0` with slots `1..K_unroll-1` masked out.

### 2.2 Multi-Slot Relative Truths → Multiple Descents per Sentence

- Because each nested relation `R` occupies its own STM slot (`τ` in `CognitiveState.trace` / `focus`, `T = 8`), a relative truth spanning multiple STM slots — e.g. `R1(S0, R2(S1, S2))` — is **not** flattened across slots inside a single descent.
- Instead, it executes **one descent per STM-resident relation/clause**:
  1. Descent 1 unrolls and descends the currently active clause/relation `R1` to `MotorCortex`.
  2. Between descents, Summit attends/activates the linked STM slot (`activate(τ)` on the paired temporal ring) holding `R2`.
  3. Descent 2 unrolls and descends `R2` to `MotorCortex`.
- Simple clauses therefore emit in a single descent, while relative/embedded clauses spanning STM slots naturally require multiple descents per sentence.

---

## 3. Moving `MotorCortex` from End of Summit to End of Descent

Split motor **intent** (Summit) from motor **execution** (end of Descent):

### 3.1 At Summit (Intent Only)
- Attention reads Attention Cortex + `CognitiveState` `(trace, focus)`.
- Summit **does not** paint onto the motor canvas and **does not** read `focus[:, 0]` directly into `MotorCortex` as a shortcut.
- Summit emits and attaches **motor intent** onto `GraphPump.Descent`:
  - `act` gate (`acting_now`, `writing`)
  - spatial `where` displacement / cursor intent (`stroke`)
  - scalar selection / pressure intent
  - top-down `SummitHeads` / focused intension driving Descent
- Any `recall()`ed idea with zero `PERCEPTS` IDs travels through this exact same path: it enters Summit focus, descends syntactically and through Σ/Π reverse, and reaches `MotorCortex` solely as a descended post-symbolic order-0 activation.

### 3.2 During Descent
1. **`symbolSpace.reverse(tick)`:** performs single-descent WFF syntactic unrolling of the focused clause intension into the static `[B, K_unroll]` ordered constituent sequence (preserving concept opacity and `.reverse()` gradients where enabled).
2. **`conceptualSpace.reverse(...)`:** runs Σ/Π reverse from those unrolled constituents down to order-0 (`bottom` activations at the **exact height of `SensoryCortex`**, right above `PerceptualSpace`).

### 3.3 At the End of Descent (`perceptualSpace.reverse` / immediately after `self.model.reverse`)
- `MotorCortex` receives the **descended post-symbolic order-0 activations** (opaque vectors; no syntax tree, no `PERCEPTS` ID lookup) gated by Summit's motor intent (`act`, `where`, pressure).
- It paints the ordered constituent stroke(s) for that descent onto the accumulating motor canvas (respecting validity masks and canvas capacity).
- It returns `motor_feedback` and `motor_trace` to `GraphPump.register` and `viterbi_carry`, preserving:
  - `Proprioception.last_stroke` on the next round,
  - local motor credit (`accumulate_motor` / `record_stroke`), and
  - single-tick ordering (no extra stale-feedback lag).

> **Backward-compatibility invariant:** Non-acting rounds (`acting_now == False` or `~writing`) keep `motor_feedback = 0` and leave the canvas untouched, matching current behavior. `remember` and `forget` stay disabled (`OperatorControl.DISABLED_TREE_OPERATORS`).

---

## 4. Retiring the `roundReverseRules` Dense `ParseFrontier` Fallback

With syntactic unrolling placed in Descent (`symbolSpace.reverse` over `CognitiveState`) instead of mutating the bottom-up parse frontier mid-parse, the `roundReverseRules` escape hatch in `bin/SentenceAttends.py` is obsolete:

- **Remove the dense fallback in `bin/SentenceAttends.py`:**
  - Retire `inverse = getattr(self.model, 'round_reverse_rules', False)` gating of `FrontierValues`.
  - Remove the live scan call to `split_entry(...)` inside `Attends`.
  - `FrontierValues` compact dual-rail provenance (`SOURCES`, `GAINS`) now applies **unconditionally** to all fixed-schedule forward parse scans — never retaining dense `74 MiB` `BUFFER` / `INTENSION` banks in the carried scan state.
- **Keep grammar `.reverse()` operators in `bin/Language.py`:**
  - These modules remain the single source of truth for inverse composition and are used by Descent's single-descent WFF unroller (and remain testable in offline unit tests).
- **Update/replace `test_round_menu_exposes_reverse_rules_and_compiled_act_flag`** in `test/test_item14_split_entry.py` to stop requiring live `split_entry` execution inside the forward `Attends` scan (or migrate the live reverse-execution assertion onto the Descent unroll path).

---

## 5. Performance, Opacity & Verification Guardrails

### 5.1 Hard Guardrails
- **Static bounded width:** `K_unroll` is fixed at compile time; zero dynamic Python loops or shape changes inside the MLX-compiled scan (`0` warm program / MLX rebuilds).
- **Compact `ParseFrontier`:** Zero dense `[B, nodes, D]` or `[B, nodes, D, 2]` carried frontier banks in fixed-schedule scans; keep the factorized `FrontierValues.swap_node` fast path (no per-tick `values.dense(before)` inside `GraphTree._attach_tree`).
- **Full concept opacity:** Zero coordinate slicing/indexing into concept vectors outside `.where` on reconstruction.
- **Disabled ops stay disabled:** `remember` and `forget` remain in `OperatorControl.DISABLED_TREE_OPERATORS`.
- **No architectural bypasses:** `recall()`ed ideas and atomic words must pass through Descent before reaching `MotorCortex`.

### 5.2 Throughput & Parity Targets
- Idle live GPU `make speed_gate`: **`STEADY >= 300 w/s`** (target: match or beat post-fix baseline **`319.65 w/s`**, `mlx_peak_mib ~3998.7 MiB`, `execute_s ~2.118s`, `out_noprep ~0.952s`, `prepare_s ~0.009s`, `Total ~3.079s`, `0` program / `0` MLX rebuilds).
- Exact sequential tick parity: `BASICMODEL_DEVICE=cpu PYTHONPATH=bin:test .venv/bin/python3 test/check_ring_parity.py --engine scan-cpu --out /tmp/ring-parity-scan-cpu` → `Exact sequential tick parity 2 bricks`.

### 5.3 Required Test Coverage
1. **Atomic 1-word descent → `MotorCortex`:** Single-word output and a `recall()`ed idea (zero `PERCEPTS` IDs) execute `MotorCortex` **after** `model.reverse` / Descent (verified with call-order instrumentation and canvas assertions).
2. **Multi-word WFF single-descent syntactic unroll:** A composed multi-word clause held at Summit unrolls inside one `symbolSpace.reverse` call into ordered constituents `[B, K_unroll]` and paints ordered strokes onto the `MotorCortex` canvas in a single descent.
3. **Multi-slot relative truth (`R1(..., R2(...))`):** Two relations spanning two STM slots (`τ`) produce two successive descents across turns/ticks (never flattened inside one descent).
4. **Unconditional compact `ParseFrontier`:** Setting `roundReverseRules=true` (or omitting it) no longer allocates dense `[B, nodes, D]` / `[B, nodes, D, 2]` carried frontier banks in fixed-schedule scans; `AuditedScan` continues to observe compact `(B, nodes, 2)` `SOURCES` (`long`) and `GAINS` ports.

### 5.4 Documentation Update Checklist
Update these documents alongside the implementation PR:
- `doc/Architecture.md` — three-cortex height diagram (`SensoryCortex` and `MotorCortex` paired above `PerceptualSpace` / `OutputSpace`).
- `doc/STM.md` — mark `roundReverseRules` / `split_entry` live scan path retired; document unconditional compact `FrontierValues` + Descent unroll for multi-slot relative truths.
- `doc/Spaces.md` — document `symbolSpace.reverse` single-descent WFF unrolling and `perceptualSpace.reverse` / end-of-Descent `MotorCortex` boundary.
- `doc/Attention.md` — split Summit motor intent from end-of-Descent motor execution.
- `todo.md` — close the `roundReverseRules` dense frontier fallback item and cross-link this spec.
