# Implicit Grounding & Same-Order Sequence Unification

**Date:** 2026-12-26
**Milestone:** Item 0.5 (Developmental Aging — `"This is Felix."`)

## 1. Problem Statement

Explicit Python-side concept/word injection bypasses the graph's own learning,
regularization, and consolidation mechanisms:

- Words should emerge from repeated perception and requests for word output,
  not from calling `Interpret.declare_word(...)`.
- Intensity perceptions should enter via `InputSpace` and consolidate through
  `OrderZero` + regularization, not from calling `ScalarPercepts.declare(...)`.
- Discourse-local indexical bindings (`"this"` → perceived object) should flow
  through the graph's temporary nodes and spreading activation, not Python
  string-parsing lookup dicts (`_indexical_bindings` / `_indexical_objects`).

## 2. Audit of Explicit Graph/Tree Manipulation in `bin/`

### Bypass helpers to remove from production teaching/forward paths
1. **`ScalarPercepts.declare`** (`bin/ScalarPercepts.py:91`) & **`TeachingMaterials.show_objects`** (`bin/TeachingMaterials.py:308`):
   directly call `owner.new_concept(order=0)` and `owner.bring_concept(atom, ...)`.
2. **`GroundedSequence.teach_definitions`** (`bin/GroundedSequence.py:6`, called from `bin/Teacher.py:1136`):
   calls `Interpret.declare_word`, `ScalarPercepts.declare`, injects reciprocal
   transitions into `ltm_store.parts`, and triggers `sleep(..., naming_cues=...)`.
3. **`GroundedSequence.bind_indexicals` / `release_indexicals` / `indexical_form`** (`bin/GroundedSequence.py:165-254`, called from `bin/Models.py:9218`):
   parses raw strings in Python with `indexicals_in(...)`, stores
   `_indexical_bindings` / `_indexical_objects` dicts on `owner.__dict__`, and
   writes directly into `owner.bind_links`.
4. **`GroundedSequence.consolidate_naming`** (`bin/GroundedSequence.py:286`, called from `bin/Models.py:15590` and `bin/Sleep.py:127`):
   reads Python `referent` / transition pairs and calls `owner.interpret.define(word, obj)`
   when a cue/partner pair appears twice; does **not** inject concepts itself, so
   its role must be checked against `test/test_item11_opening_credit.py`.
5. **`Interpret.declare_word`** (`bin/Interpret.py:659`):
   directly populates `word_descriptions`, `add_part`/`add_whole`, and
   `_populate_concept_weights`.

### Internal graph/consolidation mechanics (NOT teaching bypasses)
- `MemoryConsolidation.py:106` — internal LTM consolidation allocates concept rows
  when witnessed patterns mature.
- `ConceptHierarchy.py:75`, `FamiliarTier.py:648`, `Spaces.py:14725/14757/14857/15852/18161` —
  internal admission/promotion/weight-materialization plumbing invoked by
  `OrderZero`, `PartSpace`, and `Sleep` after observed experience.
- `IdentityRows.py:89`, `IndependentComponents.py:462` — internal identity/ICA
  seat allocation.

## 3. Design: Implicit Grounding & Same-Order Sequence Unification

1. **No explicit declaration in teaching:**
   - All `'paired word and feeling'` lessons and object presentations enter
     solely through `InputSpace` and normal `runBatch(train=True)` iterations.
   - Remove `GroundedSequence.teach_definitions`, `bind_indexicals`,
     `release_indexicals`, `indexical_form`, `TeachingMaterials.show_objects`,
     and `ScalarPercepts.declare` calls from production paths.
2. **Organic scalar admission:**
   - `ScalarPercepts.perceive` already exposes the native sensory percept row
     without declaring a concept.
   - `ScalarPercepts.join` feeds the scalar `lanes` tensor through
     `owner.order_zero_field(lanes, rows, addresses)` and `owner._compose_at_rows(...)`.
   - Repeated training presentations + `OrderZero` candidate learning +
     regularization should collapse each distinct intensity object to a single
     dominant basic-order symbol.
3. **Same-order sequence unification (`"ba"` + `"by"` → `"baby"` at basic order):**
   - Successive basic-order sub-concepts co-activate simultaneously inside the
     temporal delay/percept window during repeated perception and word-output requests.
   - That simultaneous co-activation forms a single **basic-order unit** that
     sees both sub-concepts at once — **no lowering across orders is needed**.
   - Because the unified unit remains at basic order, downstream $\Sigma/\Pi$
     edges can re-wire directly to it at the same order (matching how
     `FormLinks`/`PartSpace` chunks byte sequences into multi-byte forms at
     basic order).

## 4. Verification Question

With all explicit declaration shortcuts removed and repeated `runBatch(train=True)`
+ `Sleep` presentations through `InputSpace`:
- Does each distinct intensity object (`1.0`, `2.0`, `3.0`) converge to **one
  dominant symbol** under regularization (measuring top-1, top-2, active count
  `> 0.1`, and distinctness of argmax across objects)?
- Does repeated perception / word-output of a multi-byte word (`"baby"` / `"Felix"`)
  form a unified basic-order representation without `declare_word`?
