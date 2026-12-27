# Unify `scalar` into 1-Pixel `scene` & Route Intensity/Scene Percepts Through STM

**Date:** 2026-12-27  
**Milestone:** Item 0.5 (prerequisite for distracted noun tracking and regular `verb` at `1.80`)  
**Status:** Phases 1 and 3 built, Phase 2 built in part, on branch `claude/unify-scalar-scene-stm-percepts` (2026-12-27). See "Implementation record" at the end for what is and is not built.

---

## 1. Design Principle (Alec, 2026-12-27)

- A **scalar** is just a single pixel; a **scene** is a collection of pixels — the 3D extension of a letter to a sentence.
- There is **one** intensity modality (`scene`), using linear `[0, 1]` intensities with:
  - a **`0` anchor** (empty/nothing),
  - a **`1` anchor** (full intensity),
  - **adaptive divisions** learned from encountered intensities (`BasicPercepts.perceive_intensities` / `fall` / `learn`), and
  - **mereological part/whole chunks** of adjacent pixels (`BasicPercepts.perceive_thing` / `with_things`), producing the same mereological part/whole tree as text in the spatial-intensity modality.
- `NumericPercepts.feeling()` (the `0..∞ → 0..1` log chart) is **only** for charting unbounded numbers (`> 1`, e.g., arithmetic magnitudes) onto `[0, 1]` before perception — never a second parallel sensory pathway for `[0, 1]` intensities.

---

## 2. Current Redundancy & Bugs to Remove

1. **Scale mismatch (#2):**
   - `ScalarPercepts._felt()` warps `64/255.0` (`0.25098`) through [`NumericPercepts.feeling()`](../../bin/NumericPercepts.py#L18-L27) → `0.18298` (percept row **`5`**).
   - [`ImagePercepts.perceive()`](../../bin/ImagePercepts.py#L38-L55) feeds `64/255.0` linearly to `BasicPercepts.perceive_intensities` (percept row **`10`**).
   - Consequently, teaching `Felix` on `scalar=64/255.0` fails to match even a 1-pixel `scene=[[8, 10, 0, 64]]`.
   - Baseline probe ([`test_noun_tracking_and_verb_probe.py`](../../test/test_noun_tracking_and_verb_probe.py)):
     ```
     Felix_objs=(165,) Ciao_objs=(171,)
       scalar Felix alone: observed=(165,) active={'Felix': 0.0, 'Ciao': 0.0, '_field': (0, 0)}
       1-pixel Felix alone: observed=(None,) active={'Felix': 0.0, 'Ciao': 0.0, '_field': (0, 0)}
       2-pixel t0 (Felix+Ciao): observed=(None,) active={'Felix': 0.0, 'Ciao': 0.0, '_field': (0, 0)}
       2-pixel t1 (Felix moved+Ciao stayed): observed=(None,) active={'Felix': 0.0, 'Ciao': 0.0, '_field': (0, 0)}
     ```
2. **Parallel `ScalarPercepts` fork:**
   - `InputSpace._scalar_values`, `bin/ScalarPercepts.py`, `BasicPercepts.perceive_value`, `WhereRegistry` `'scalar'` slice, and special-case hooks across 14 files:
     - [`bin/FamiliarTier.py`](../../bin/FamiliarTier.py)
     - [`bin/GroundedSequence.py`](../../bin/GroundedSequence.py)
     - [`bin/SentenceField.py`](../../bin/SentenceField.py)
     - [`bin/Models.py`](../../bin/Models.py)
     - [`bin/Spaces.py`](../../bin/Spaces.py)
     - [`bin/ModelAttention.py`](../../bin/ModelAttention.py)
     - [`bin/PerceptField.py`](../../bin/PerceptField.py)
     - [`bin/IntuitionField.py`](../../bin/IntuitionField.py)
     - [`bin/OutputOccurrences.py`](../../bin/OutputOccurrences.py)
     - [`bin/Output.py`](../../bin/Output.py)
     - [`bin/Articulation.py`](../../bin/Articulation.py)
     - [`bin/BasicPercepts.py`](../../bin/BasicPercepts.py)
     - [`bin/WhereRegistry.py`](../../bin/WhereRegistry.py)
     - [`bin/AssessmentMath.py`](../../bin/AssessmentMath.py)
3. **Single-pixel side door (#3):**
   - [`GroundedSequence.observed()`](../../bin/GroundedSequence.py#L79-L119) checks `len(scene) == 1`, returning `(None,)` for any multi-actor scene with distractors.
   - [`Articulation.py`](../../bin/Articulation.py#L175) assumes `scene[0].shape == (len(ids), 1)`.
4. **Dropped conceptual field on text-empty frames (#4):**
   - [`ImagePercepts.attach()`](../../bin/ImagePercepts.py#L78-L130) reads pixels and things through the shared `PerceptBank` and order-zero `Sigma` into `record.open_field`.
   - However, [`ModelAttention.py`](../../bin/ModelAttention.py#L290-L296) and `SentenceAttends` only stage word units (`_attention_forms`, returning early when `W == 0`).
   - With `text=""`, no STM parse closes, so `record.understanding_field` stays `None`.
   - [`Models.py`](../../bin/Models.py#L21567-L21576) replaces `understanding_field=None` with an empty 0-row `ConceptualField`, and [`SentenceField.publish()`](../../bin/SentenceField.py#L14-L22) overwrites `conceptualSpace.subspace` with that 0-row tensor (`torch.Size([0])`, `(0, 1, 1, 2)`).

---

## 3. Phase 1 — Collapse `scalar` into 1-Pixel `scene`

1. **[`bin/Spaces.py`](../../bin/Spaces.py) (`InputSpace.prepInput` & `scene_pixels`):**
   - Treat `dict(text=..., scalar=v)` as thin input sugar that normalizes `scalar=v` into a 1-pixel `scene=[[0, 0, 0, level]]` (when `scene` is not already supplied).
   - Values in `0 <= v <= 1` stay linear `v`. Unbounded values `v > 1` are charted via `NumericPercepts.feeling(v)` before perception (keep decoding contract explicit — see Pitfalls).
   - Eliminate separate `self._scalar_values` runtime branching downstream.
2. **[`bin/ImagePercepts.py`](../../bin/ImagePercepts.py) & [`bin/BasicPercepts.py`](../../bin/BasicPercepts.py):**
   - Keep `perceive_intensities` + `with_things` as the single sensory intensity + mereological chunking path.
   - Ensure the `0` anchor (empty/background), `1` anchor, and adaptive learned divisions handle both 1-pixel and multi-pixel scenes identically.
   - Ensure `ImagePercepts.attach()` handles `scalar=0.0` (empty scene / zero anchor) cleanly.
3. **Remove parallel `ScalarPercepts` hooks across callers:**
   - Remove `ScalarPercepts.join`, `ScalarPercepts.commit`, `ScalarPercepts.place_row`, `ScalarPercepts.observed_atom`, `BasicPercepts.perceive_value`, and the `'scalar'` slice in [`bin/WhereRegistry.py`](../../bin/WhereRegistry.py#L349) once all callers flow through `ImagePercepts`:
     - `FamiliarTier.py`, `SentenceField.py`, `PerceptField.py`, `IntuitionField.py`, `Output.py`, `Articulation.py`, `OutputOccurrences.py`, `WhereRegistry.py`, `AssessmentMath.py`.
   - Simplify [`bin/Output.py`](../../bin/Output.py#L215-L260) motor decoding to read `basic.felt(atoms)` directly (applying inverse `NumericPercepts.number()` only when a caller explicitly requests unbounded numeric readout).
4. **Retire `bin/ScalarPercepts.py`:**
   - Delete `bin/ScalarPercepts.py` (or leave a minimal migration shim only if existing checkpoint loading requires it; verify reload parity).

---

## 4. Phase 2 — Process Intensity/Scene Percepts & Things Through `ConceptualField` + STM Like Words

1. **[`bin/Models.py`](../../bin/Models.py#L21567-L21576) & [`bin/SentenceField.py`](../../bin/SentenceField.py):**
   - Stop replacing `understanding_field=None` with an empty 0-row `ConceptualField` when `record.open_field` carries active sensory/scene concepts.
   - Preserve and publish the perceived conceptual field on `conceptualSpace.subspace` even when `text=""`.
2. **[`bin/ModelAttention.py`](../../bin/ModelAttention.py#L290-L296) & `SentenceAttends`:**
   - Do not return early at `W == 0` when a stream carries a `scene`.
   - Stage perceived pixel/thing chunks from the unified `PerceptBank` (each pixel or mereological `thing` at its `(where, when)` span) into the same attentional unit buffer as word forms so `look` / `enqueue` / chunking / binding in STM operate over visual objects identically to words.
3. **[`bin/GroundedSequence.py`](../../bin/GroundedSequence.py#L79-L119) & [`bin/Articulation.py`](../../bin/Articulation.py#L175):**
   - Remove the `len(scene) == 1` restriction in `GroundedSequence.observed()` and the `(len(ids), 1)` single-pixel assumption in `Articulation.py`.
   - Multi-actor scenes (`2+` pixels/things) must surface every recognized object concept (and its `(where, when)`), enabling distracted noun tracking and 2-tick `perceptDelay` verb grounding (`"Felix moved, Ciao stayed"`).
4. **Architectural invariants:**
   - Pure local learning (`noBackprop=true`, `sigmaPiCostCritic=true`), no explicit tree manipulation.
   - Zero new `_concept_row_of(` calls outside `CONCEPTUAL` ([`test_item135_symbol_access.py`](../../test/test_item135_symbol_access.py)).
   - Zero host syncs on the compiled fast path.

---

## 4.5 Phase 3 — Cross-Modal Simultaneous Reading Column

Today, [`BasicPercepts.read_bank()`](../../bin/BasicPercepts.py#L3209-L3295) constructs `PerceptField.values` as a strict block-diagonal concatenation of `sentence.values` (columns `0..K_text-1`, image rows zero) and `lanes_img` (columns `K_text..K_text+K_img-1`, text rows zero). As a result, **no reading column ever has a text percept and an intensity/thing percept co-active together**.

- Whenever a stream carries both text and a scene at the same opening timestamp (`when`), include a **joint cross-modal bracket reading column** combining the sentence-level text percepts and the scene-level intensity/thing percepts at their shared opening `when`.
- Keep the individual per-word (`0..K_text-1`) and per-pixel/thing (`K_text..K_text+K_img-1`) columns intact for localization and [`ImagePercepts.put_back()`](../../bin/ImagePercepts.py) / `charge`.
- Verify `ImagePercepts.put_back()` / `charge` ignores non-pixel bracket columns (confirm no regression on single-pixel place filtering) and that text-only batches (`scenes=None`) short-circuit cleanly with zero overhead.
- Ensure order-0 Σ/Π basic concepts (`owner.order_zero` and `OrderFieldPi` / `simultaneous`) read this joint column so basic concepts genuinely integrate text and intensity percepts by co-activation rather than relying solely on `owner.definitions` / `PerceptCollections`.

---

## 5. Verification Contract

### Unit tests
- **Cross-modal co-activation:** On a multimodal frame (e.g., `dict(text="Felix", scene=[[8, 10, 0, 64]])`), assert `PerceptField.values` has at least one reading column with **both** text percept rows and intensity/thing percept rows simultaneously non-zero, and that a basic concept receives joint evidence from both modalities in that same reading.
- [`test/test_noun_tracking_and_verb_probe.py`](../../test/test_noun_tracking_and_verb_probe.py):
  - `Felix` grounded on 1-pixel `[[0, 0, 0, 64]]` (or `scalar=64/255.0`) **is** recognized on 1-pixel `[[8, 10, 0, 64]]` **and** on 2-pixel distracted frames `t0`/`t1` alongside `Ciao`.
  - `conceptualSpace.subspace._concept_activations` carries non-zero activations for `Felix` and `Ciao` (no longer `(0, 1, 1, 2)`).
  - `test_two_tick_percept_delay_separates_moving_vs_staying_pixel_places` continues to separate shared (staying) vs. changed (moving) rows.
- Existing suites (all must pass with no `xfail` / `skip` / fixed seeds):
  - `test/test_indexical_prerequisites.py`
  - `test/test_temporal_delay_foundation.py`
  - `test/test_item16_scene.py`
  - `test/test_knowing_compaction.py`
  - `test/test_teacher_gate.py`
  - `test/test_item135_symbol_access.py`
  - `test/test_doc_links.py`

### Gates
- `make age_gate` — must certify age **`>= 1.75`** (keep `Makefile` free of hardcoded `--min-age`).
- `make speed_gate` — must pass **`>= 290.98 w/s`** steady, `0` warm rebuilds; report the 4-line warm steady-brick breakdown.

---

## 6. Pitfalls & Guardrails

- **Compiled text-only fast path:** `make speed_gate` runs text-only batches (`scenes=None`). Scene staging in `ModelAttention`, `SentenceAttends`, and `Models` must short-circuit cleanly with zero extra tensor ops or graph breaks when `scenes` is `None`.
- **`this=1.0, that=2.0` bidirectional test (`test_indexical_prerequisites.py`):** Uses scalar values `0.0`, `1.0`, and `2.0`. Ensure values `> 1.0` are either charted via `feeling()` consistently on both input and numeric readout, or cleanly specified so `test_this_and_that_bidirectional_symbol_grounding` stays green.
- **Percept delay (`perceptDelay=true`):** Do not drop the `delayed_percepts(..., present_only=False)` and `keep_concept_activations` behavior currently invoked inside `ScalarPercepts.join`. Move/preserve them on the unified `ImagePercepts` / `cs_read_bank` / `open_field` path so `test_temporal_delay_foundation.py` and `test_two_tick_percept_delay_separates_moving_vs_staying_pixel_places` stay green.
- **Checkpoints & `WhereRegistry`:** Removing the `'scalar'` slice from `WhereRegistry` changes coordinate offsets; verify checkpoint save/reload parity across `test_indexical_prerequisites.py`, `test_teacher_gate.py`, and `make age_gate`.

---

## Implementation record (Claude, 2026-12-27)

**Built.**

- **Phase 1.** `dict(text=..., scalar=v)` is a scene of one pixel at the box's first place (`InputSpace.scalar_pixel`): linear for `0 <= v <= 1`, `feeling(v)` for `v > 1`. A model with no declared `sceneShape` has a `scene` range of one place at the address the `scalar` range had, so every other range keeps its addresses. `bin/ScalarPercepts.py`, `InputSpace._scalar_values`, `BasicPercepts.perceive_value` and the `'scalar'` slice are gone; what named an intensity's object lives in [ImagePercepts.py](../../bin/ImagePercepts.py) for any image.
- **Phase 2 (field and objects).** A row with a scene and no parse publishes what its opening read (`Extension.understand`, `Models.py`), so `conceptualSpace.subspace` is no longer a 0-row field. `GroundedSequence.observed_objects` gives every recognized object of a row with its `(where, when)`; `observed` gives the one cue only where the image has one object.
- **Phase 3.** A row with words and a scene has one more reading, last, holding both modalities' percepts at the opening's `when`, over the bracket from the words to the scene ([BasicPercepts.py](../../bin/BasicPercepts.py) `read_bank`, [ImagePercepts.py](../../bin/ImagePercepts.py)). Order zero reads it as any reading. `put_back` / `charge` take single places inside the scene's box only, so it gives nothing back there ([test_cross_modal_reading.py](../../test/test_cross_modal_reading.py)).

**Not built.**

- **Phase 2, attention.** `ModelAttention` still returns at `W == 0`, and pixel/thing chunks are not staged into the attentional unit buffer beside word forms. Scene percepts reach the field, the percept delay and MTM, not the attention buffer.

**Poor or limited results, recorded as they are.**

- Felix and Ciao read non-zero in `_concept_activations` on every probe frame, but softly (about 0.03 of a normalized field of 192 concepts) and not selectively by place: those objects are concepts of type `object`, not percept collections, so their crisp recognition comes from MTM (`observed_objects`), not from the Sigma reading.
- The joint reading gives order zero co-activation; nothing yet learns a word-object Pi conjunction from it, and naming still goes through `owner.definitions` / `PerceptCollections`.
- The linear-below-1, charted-above-1 contract is not monotonic across 1: `1.0` is the top level and `2.0` charts to about `0.52`. Tests that used `1, 2, 3, 4` as one number line were restated with intensities inside `[0, 1]`. A number above 1 is kept to the nearest of 256 levels in chart space.
- `alone()` (one object of an image) remains where a word said with an image names its object; with several objects the saying names none. This is the remaining single-object case.
- Two tests fail on `origin/main` and still fail: `test_grounded_number_lesson.py::test_explicit_grounding_survives_sleep_and_reload` and `test_item18_perceptual_scalar.py::test_repeated_scalar_observations_keep_evidence_without_admission_after_open_read`.
