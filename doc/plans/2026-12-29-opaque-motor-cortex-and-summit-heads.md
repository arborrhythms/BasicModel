# Opaque Post-Symbolic Motor Cortex & N-Head Summit Descent

**Status:** Spec (ready for implementation)  
**Date:** 2026-12-29  
**Baseline:** `origin/main` (`b40922fcf2`)

## 1. Three-Cortex Architecture

- **Sensory Cortex** (bottom of the graph): graph-only; fills the bottom of `CognitiveState`.
- **Attention Cortex** (top of the graph, dual to Sensory Cortex): graph-only; folded from the stable Σ/Π graph.
- **Motor Cortex**: written directly by **Attention** at Summit, informed by Attention Cortex + STM.
- **`CognitiveState`**: the live activation trace of all percepts and symbols across the stable graph (not a fourth cortex).

Readiness contracts across the subjective cycle:

| Stage | Contract |
| --- | --- |
| Start of Summit | Sensory Cortex and Attention Cortex ready (both graph-only) |
| During Summit | Attention reads Attention Cortex + STM; writes opaque post-symbolic values and `N` attention heads |
| End of Summit / Descent | Motor Cortex holds opaque post-symbolic output values; `N` attention heads participate in top-down descent |

## 2. Problem Statement

Today, `MotorCortex.junctions` (`bin/MotorCortex.py:395-485`) and `Articulation.from_tree` (`bin/Articulation.py:298-316`) still write **basic percept IDs** (`tree[C.PERCEPTS]`) onto `buffer.painted` (`MotorJunctions(ids, power, where, pressure)`), a leftover from when motor output resembled reconstruction:

1. `SentenceAttends._held_field` (`bin/SentenceAttends.py:4150`) **re-ascends** those painted percept IDs via `slot_readings(..., motor=True)` back into a `MotorCortex(HeldField)`.
2. `Output.single_output` (`bin/Output.py:121`) then calls `model.reverse(..., field=field)` to **descend** them back down to bytes/pixels.
3. Because `recall()` deposits a concept (`BUFFER`) and symbol seat (`ROWS`) into STM with `PERCEPTS == -1` and `PERCEPT_ACTIVITY == 0`, `Articulation.from_tree` sets `ready = False` and **drops recalled memories on the floor** — making `0.58 s1_store_remember` (`store`/`recall`) unable to speak `'Felix'` on visual-only probes regardless of training length.

## 3. Target Design

### 3.1 Raw Opaque Post-Symbolic `MotorCortex` Writes at Summit

- At Summit (`SummitMotor` / `MotorCortex.junctions` / `GraphPump.act`), Attention writes **raw opaque post-symbolic values** directly to `MotorCortex`: opaque concept/motor vectors (`[B, ...]`) together with `.where` and `pressure` — **no percept IDs, no tree structure, and no indexing/slicing into concept vectors**.
- Retire the legacy `tree[C.PERCEPTS]` requirement on `buffer.painted` and remove the redundant `slot_readings(..., motor=True)` percept→concept re-ascent.
- At sentence output (`Output.single_output` / `MotorCortex` decoding), decode the accumulated raw opaque motor values directly through `OutputSpace` / `model.reverse(...)`, using `.where` only for percept placement during reconstruction/rendering.
- Both perceived and `recall()`ed STM concepts (including concepts with `PERCEPTS == -1`) must flow through this single opaque Summit → Motor Cortex path without requiring a separate descent at Summit.

### 3.2 `N` Summit Attention Heads Participating in Descent

- `SummitHeads` (`bin/AttentionRF.py:382-459`) already emits `N = architecture.attentionHeads` opaque `(idea, order)` concept vectors via `SummitHeads.emit`.
- Wire those `N` opaque concept heads directly into top-down **descent** (`GraphPump` / `Salience` / `SensoryField` expectation and `visualize`/`imagine`), preserving concept opacity (no slicing into concept coordinates except `.where` on reconstruction).
- Keep the representation static in `N` and `dim` across bricks so `mlx-native` compiles a single layout.

## 4. Invariants & Constraints

- **No architectural bypasses:** no side-car readouts, no external heads, no special-casing `recall()` outside the canonical Summit → Motor Cortex path.
- **Full concept opacity:** never index or slice into concept vectors outside `.where` on reconstruction to locate percept content (see `OpenIssues` in `todo.md`).
- **Static compiled shapes:** preserve 0 warm rebuilds and `make speed_gate` (`STEADY >= 300 w/s`, `mlx-native`).
- **Exact parity:** preserve exact eager/sequential parity via `test/check_ring_parity.py --engine scan-cpu`.
- **Disabled ops stay disabled:** keep `remember` and `forget` in `DISABLED_TREE_OPERATORS` (`todo.md` `### OpenIssues`).

## 5. Verification

1. **Recalled-concept speech regression test:** prove a `recall()`ed STM concept (with `PERCEPTS == -1`) flows through Summit → opaque `MotorCortex` → `Output.single_output` and produces non-empty spoken output without relying on `tree[C.PERCEPTS]`.
2. **`N`-head descent regression test:** verify `N = architecture.attentionHeads` (`N >= 1` and `N > 1`) opaque `SummitHeads` vectors participate in top-down descent.
3. **CPU pytest sweep:** `test/test_stm_remember_recall.py`, `test/test_decoupled_school.py`, `test/test_item14_tree_operators.py`, plus relevant motor/conditioning tests (`test/test_animus_conditioning.py` if present).
4. **CPU ring parity:** `BASICMODEL_DEVICE=cpu PYTHONPATH=bin:test .venv/bin/python3 test/check_ring_parity.py --engine scan-cpu --out /tmp/ring-parity-scan-cpu`.
5. **No regressions to `test_school_rehearsal_reuses_native_scan_layout`.**
