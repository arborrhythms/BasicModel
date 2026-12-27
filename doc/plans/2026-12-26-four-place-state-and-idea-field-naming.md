# Four-Place `.state` Ownership & `idea` / `field` Naming Cleanup

**Date:** 2026-12-26
**Related:** [Spaces](../../doc/Spaces.md), [Item 0.8 STM Intensions & Graph Extensions](2026-12-25-item-08-stm-intensions-graph-extensions.md), [Testing](../../doc/Testing.md)

## 1. Motivation & Drift Identified

Auditing `main` (`5f996fc990` / `fdd7335ff4`) against the intended `.state` and operator architecture identified three drifts:

1. **Terminology drift (`code` / `poles` → `idea` / `field` or `truth`):**
   - `bin/Language.py` still uses `representation='code'` and `representation='poles'` across `NotLayer`, `MeasureLayer`, `IsLayer`, `IsNotLayer`, `MeasureRelationLayer`, `MeasureLPLayer`, `CollapseLayer`, and `NonLayer`.
   - `MeasureLayer`, `MeasureRelationLayer`, `MeasureLPLayer`, and `CollapseLayer` currently return an identity pass-through (`lambda form: form`) in `'code'` mode instead of acting on dual-rail `Intension(pos, neg)`.
2. **Sensory Cortex on percepts still writes 2-place `.phase`:**
   - `bin/architecture.py` defines `STATE_WIRES = NODE_STATE_WIRES = 4` alongside legacy `PHASE_WIRES = 2`.
   - `BasicPercepts.py` (`state_of`, `has_state`, `stamp_bank_state`) still stamps only a 2-place `(sought, avoided)` salience pair (`(s, 1 - s)`) onto `PerceptBank.table`, and `PerceptField` (`bin/PerceptField.py`) carries only 2-lane `values` with no `.state`.
   - `SensoryField` (`bin/SensoryField.py`) already holds separate observed (`obs_mean/count`) and top-down (`img_mean/count`) sources and exposes 4-place `.state`, plus the rational/quadratic combination `z = (b I + O I + alpha O) / (b + 1 + alpha)`, but that 4-place `.state` is not written onto `PerceptBank` / `PerceptField`.
3. **Attention Cortex on concepts splits `.state` across three inconsistent containers:**
   - `CognitiveState.state` (`bin/CognitiveState.py`) has the right `[B, V_total, 4]` shape (`node_state(opened, symbols)` across concepts, temporary `bind()` seats, and appended percept slots).
   - `ConceptualField` (`bin/Understanding.py`) carries only 2-lane `evidence` with no `.state`.
   - `STMChunks` (`bin/Memory.py`) carries three overlapping slots: `C.TRUTH` (2), legacy `C.PHASE` (2, still written from `buffer.state` in `SentenceAttends.py`), and `C.STATE` (4, copying `C.TRUTH` at deposit).

---

## 2. Specification

### 2.1 Operator Representations: `idea` vs. `field` (`truth`)

Rename operator representation names across `bin/Language.py` and all callers/tests:

- **`representation='idea'`** (replaces `'code'`): operates on an STM dual-rail `Intension(pos, neg)` (`[..., D, 2]`).
- **`representation='field'`** (replaces `'poles'`, accepting `'truth'` as the single-pair alias when operating on one `(t, f)` truth-value pair): operates on extensional Belnap evidence pairs `(t, f)` (`[..., 2]`).
- Update `NotLayer`, `MeasureLayer`, `IsLayer`, `IsNotLayer`, `MeasureRelationLayer`, `MeasureLPLayer`, `CollapseLayer`, `NonLayer`, and any other `representation=` grammar layers in `bin/Language.py` (reject invalid names loudly; remove legacy `'code'`/`'poles'` once callers are migrated).

### 2.2 `measure` and `collapse` on Dual-Rail `idea` (`Intension`)

Replace the `lambda form: form` pass-through in `MeasureLayer`, `MeasureRelationLayer`, `MeasureLPLayer`, and `CollapseLayer` under `representation='idea'` with explicit dual-rail operations over `Intension(pos, neg)` (using `positive(x)` on intake if a single vector enters):

| Operator | Action on `Intension(pos, neg)` |
| :--- | :--- |
| `NotLayer` (`not`, `is_not`) | `Intension(neg, pos)` (already implemented) |
| `MeasureLayer`, `MeasureRelationLayer` (`not-both`, K3) | `m = torch.minimum(pos, neg); Intension(pos - m, neg - m)` |
| `MeasureLPLayer` (`not-neither`, LP) | `M = torch.maximum(pos, neg); Intension(pos + 1 - M, neg + 1 - M)` |
| `CollapseLayer` (Boolean, oriented `beta`) | `choose = (pos > neg) \| ((pos == neg) & (beta >= 0)); Intension(choose.to(pos), (~choose).to(neg))` |

Keep `Intensions.collapse_edge` (`torch.clamp_min(pos - neg, 0.)`) solely at the single-vector graph boundary; STM intensions remain uncollapsed dual-rail pairs.

### 2.3 Unified 4-Place `.state = (t_perc, f_perc, t_attn, f_attn)`

**Core invariant:** Preserve all four values `(t_perc, f_perc, t_attn, f_attn)` (`STATE_WIRES = 4`) in `.state` without mixing or overwriting open-awareness perception (`OA = (t_perc, f_perc)`) when focused attention (`FA = (t_attn, f_attn)`) changes. Derive errors and readouts on demand from `.state`:

- **Combination formula (`SensoryField.combine_top_down`):**
  `z = (b I + O I + alpha O) / (b + 1 + alpha)` — wide-open attention (`O = (1, 1)`, `alpha = 0`) preserves input `I`, attenuating attention reduces discrepancy while preserving luminosity, and an exact match eliminates reconstruction error with full luminosity.
- **Luminosity & error:** Derived on demand from `.state` (preservation of input evidence vs. reconstruction error between OA and FA), never cached over OA.
- **Relational readouts (`FieldLogic.py`):** `align()`, `speaker_alignment()`, `measure()`, `collapse()`, and `logic_lanes()` read all four places cleanly without mutating `.state`.

#### Sensory Cortex writes 4-place `.state` on percepts
- Upgrade `BasicPercepts.py` (`state_of`, `has_state`, `stamp_bank_state`) from legacy 2-place `PHASE_WIRES = 2` to 4-place `STATE_WIRES = 4` storing `(t_perc, f_perc, t_attn, f_attn)` directly on `PerceptBank.table` (keeping OA intact when top-down attention stamps FA).
- Expose 4-place `.state` on `PerceptField` (`bin/PerceptField.py`), consistent with `SensoryField.state`.
- Retire `PHASE_WIRES = 2` once all `PerceptBank` readers/writers migrate to `STATE_WIRES = 4` (provide a strict checkpoint/state load path or migration where needed).

#### Attention Cortex writes 4-place `.state` on concepts
- Retain `CognitiveState.state` (`[B, V_total, 4]`, `node_state(opened, symbols)`) as the live Attention Cortex carrier covering concepts, temporary `bind()` seats, and appended percept slots.
- Expose 4-place `.state` on `ConceptualField` (`bin/Understanding.py`) pairing OA evidence with FA attention.
- Consolidate `STMChunks` (`bin/Memory.py`) to retire the legacy 2-place `C.PHASE` duplicate (still stamped from `buffer.state` in `bin/SentenceAttends.py`), keeping unified 4-place `C.STATE` as the single provenance slot (and keeping `C.TRUTH` strictly for evaluated relational readouts without overwriting `C.STATE[..., :2]`).

---

## 3. Verification Criteria

1. **4-place `.state` unit tests:** Verify shape `[..., 4]`, OA invariance under FA updates, full-open identity, and exact-match zero error + full luminosity on `PerceptBank`, `PerceptField`, `SensoryField`, `CognitiveState`, `ConceptualField`, `STMChunks`, and `Extension.Node`.
2. **`idea` / `field` (`truth`) operator tests:** Verify `NotLayer`, `MeasureLayer`, `MeasureRelationLayer`, `MeasureLPLayer`, `CollapseLayer`, and `NonLayer` under `representation='idea'`, `'field'`, and `'truth'`, including K3/LP/Boolean dual-rail behavior on `Intension` and boundary `collapse_edge`.
3. **Regression & performance gates:**
   - `test/test_item08_state.py`, `test/test_indexical_prerequisites.py`, `test/test_balanced_placement.py`, `test/test_doc_links.py` (all passing, no `xfail`/`skip`, no fixed seeds).
   - `make speed_gate` (`>= 290.98 w/s`, `0` program/MLX rebuilds).
   - `make age_gate` (`1.00`).
