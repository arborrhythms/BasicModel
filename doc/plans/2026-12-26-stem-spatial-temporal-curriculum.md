# Dynamic STEM Spatial-Temporal Curriculum & Trainer (`32×32×1` + `perceptDelay`)

*Design spec, 2026-12-26. Foundation landed on `main`; dynamic generator and trainer assigned to Codex on branch `codex/dynamic-stem-spatial-temporal-trainer`.*

## 1. Purpose

Move BasicModel past Age `1.75` (`test_echo_a_sentence_of_two_words`) toward genuine grounded comprehension (Age `2.0+` and beyond) without memorizing a handful of fixed sentences or anthropomorphizing every lesson.

Key user requirements:
- **1A — Temporal scalar delay:** Support 1-scalar channel comparisons over consecutive ticks (`staying`: $v \to v$, `running` / changing: $v \to v + \Delta$).
- **1B — `32×32×1` visual/spatial grid:** Unify multi-actor scenes, native `28×28` MNIST digits (no downsampling, 4-pixel margin for translation variation), and Euclidean geometry primitives on one `32×32×1` `sceneShape`.
- **1C — Anti-luck multi-actor contrasts:** Every discriminative motion scene must contain **at least two actors doing different things** in the same scene (e.g., one moves while another stays, or two move in different directions/distances), with randomized actor identities, coordinates, directions, distances, and questions so guessing cannot succeed.
- **Scale — Thousands of dynamic examples:** Do not train on 1–2 hand-written examples. Build a streaming deterministic procedural generator producing thousands of fresh episodes dynamically (`--examples 2000+`, unbounded stream) across disjoint `train` / `validation` / `test` splits.
- **Non-anthropomorphic STEM first:** Prefer precise spatial-mathematical descriptions (`"pixel one moved three spaces to the right, pixel two stayed."`) alongside the classic Age `2.0` named cast (`Felix → who`, `Ciao → who`, `Felix ran → who ran?`, `Felix ran, Ciao stayed → who stayed?`), then build up to MNIST digit/pixel-value QA and Euclid's axioms, lines, planes, and multi-premise deduction.
- **Gate reporting:** The age gate reports the model's current certified age (`Age gate: model age is X.XX years`), not the next unmet step.

## 2. Foundation Already on `main`

- [MM_early.xml](../../data/MM_early.xml): `<sceneShape>32 32 1</sceneShape>` and `<perceptDelay>true</perceptDelay>`.
- `ScalarPercepts.py` (retired 2026-12-27; a scalar is now a one-pixel scene read by [ImagePercepts.py](../../bin/ImagePercepts.py)): `join()` now calls `owner.delayed_percepts(lanes, rows, present_only=False)` and passes the delayed `(t-1)` columns into `owner.order_zero_field(read_lanes, read_rows, addresses)`, while keeping present-only `lanes`/`rows` in `_percept_field` (`row_tensor < basic_percepts.capacity`). It also reads `owner._delay_state('concept')[1]` as `previous` in `_compose_at_rows` and calls `owner.keep_concept_activations(updated, addresses)`.
- [Teacher.py](../../bin/Teacher.py):
  - Gate progress prints `Age gate {status}: model age {current_age:.2f} years` and `--gate` stdout prints `Age gate: model age is {age:.2f} years` plus a JSON summary omitting `next_barrier` (`gate.json` retains both `achieved_age` and `next_barrier`).
  - Note: `educate_to_age()` deliberately does **not** call `open_assessed_operators()` mid-echo-gate because opening `surface`/`symbolize`/`interpret` flips `OperatorControl.answers_once()` (`bin/Language.py`) from `True` to `False` before the generate walk is trained (confirmed on `MM_early.xml`: `one word` dropped `8/8 -> 0/8` on reload at age `1.70`). Opening operators belongs inside `DynamicSTEMTrainer` (Section 3.3).
- Existing corpus/scene infrastructure to reuse (do not duplicate unnecessarily):
  - [felt_world_corpus.py](../../bin/felt_world_corpus.py) (event predicates and spatial concepts)
  - [AssessmentStages.py](../../bin/AssessmentStages.py) (local MNIST loader `data/MNIST/raw`, stage specs, `unperceived_indexicals`)
  - [SyntheticMath.py](../../bin/SyntheticMath.py) (`Example` dataclass)
  - [TeachingMaterials.py](../../bin/TeachingMaterials.py) (`object_levels`, `indexical_lessons`)

## 3. Target Architecture (for Codex)

Add two focused modules plus a CLI hook in [Teacher.py](../../bin/Teacher.py):
- `bin/STEMCurriculum.py` — infinite deterministic procedural episode generator across all 5 bands below, with hash-partitioned / seed-disjoint `train`, `validation`, and `test` splits and held-out combinations (actor pairs, distances, directions, MNIST samples, geometric templates).
- `bin/DynamicSTEMTrainer.py` — streaming dynamic training & evaluation loop over thousands of generated episodes (`--examples 2000+`, configurable per band/epoch), supporting batched lanes (`batch_size`), pure local learning (`noBackprop=true`, `sigmaPiCostCritic=true`), spiral review of earlier bands, `Sleep` consolidation between context and question / periodic checkpoints, and per-band accuracy vs. chance baselines.
- CLI hook `--stem-train` in [Teacher.py](../../bin/Teacher.py) (leaving `--gate` and `--teach-stages` behavior intact).

### 3.1 Five Curriculum Bands

| Band | Focus | Modalities | Examples & Anti-Luck Design |
| --- | --- | --- | --- |
| **1. Identity & Class (`who` / `what`)** | Ground entities to distinct intensities and lift to wh-classes | 1-scalar and/or 1-pixel `32×32×1` scene + text | Both pixel identities (`pixel one`..`pixel nine`) and named cast (`Felix`, `Ciao`, `Aster`, ...). `Felix → who`, `Ciao → who`, `pixel one → what`, `pixel two → what`. Held-out actor identities/intensities tested separately. |
| **2. 1-Scalar Temporal Delay (1A)** | Constant vs. changing intensity across consecutive ticks | 1-scalar + text | $t_0 \to t_1$: constant ($v \to v$, stayed) vs. shifted ($v \to v + \Delta$, ran/changed). Varied base intensities, signs, and magnitudes; never repeat one fixed pair. |
| **3. Multi-Actor `32×32×1` Spatial-Temporal Contrasts (1B + 1C)** | Simultaneous actors doing different things on `32×32×1` | `32×32×1` scene + text | `2` to `6+` non-overlapping actors across ticks $t_0 \dots t_k$. **Mandatory contrast:** in discriminative episodes at least one actor moves (`k` spaces, `1 <= k <= 6`, cardinal directions `left`/`right`/`up`/`down`, in-bounds, collision-free) while at least one other stays at its exact `(x, y)`. STEM phrasing: `"pixel one moved three spaces to the right, pixel two stayed."` → `"what moved?"`, `"what stayed?"`, `"how far did pixel one move?"` (`"three"`), `"which way did pixel one move?"` (`"right"`). Named variant: `"Felix ran"` → `"who ran?"`, `"Felix ran, Ciao stayed"` → `"who stayed?"` / `"who ran?"`. Also cover multi-step trajectories and relative motion (approaching, receding, touching, stopping). |
| **4. Native `28×28` MNIST + Language on `32×32×1`** | Native digit recognition (zero downsampling) + pixel-value QA | `32×32×1` scene (offset `28×28` from `data/MNIST/raw`) + text | Random valid offsets inside the 4px margin (`dx, dy in 0..4`) for translation robustness. Questions over digit identity, pixel/region intensity comparisons (brighter/dimmer/max pixel), two-digit comparison across ticks, and moving-digit motion/position shifts on `32×32×1`. Strict train/val/test split using official MNIST train/test sets. |
| **5. Euclid's Axioms, Lines, Planes & Deduction on `32×32×1`** | Points, segments, lines, polygons, circles, axioms, multi-premise deduction | `32×32×1` scene + multi-turn text | Procedural figures drawn natively on `32×32×1`: horizontal/vertical/diagonal segments, parallel vs. intersecting lines, triangles/rectangles/squares, circles/radii, midpoint, collinearity, perpendicularity, congruence, containment, symmetry. Multi-turn deduction combining memory, verbs, and axioms (e.g., `"is pixel three on the line through pixel one and pixel two?"`, `"do line one and line two intersect?"`, `"if pixel one moves two spaces up, is it on the line?"`, transitivity of equality/length/parallelism). |

### 3.2 Dynamic Scene & Split Invariants

- Every scene pixel `[x, y, z, steps]` satisfies `0 <= x < 32`, `0 <= y < 32`, `z == 0`, `1 <= steps <= 255`, with unique `(x, y)` coordinates per frame.
- Every anti-luck contrast scene verifies directly from its frame tensors that `pos(t1) != pos(t0)` for the moving actor(s) and `pos(t1) == pos(t0)` for the staying actor(s), and derives the ground-truth answer directly from those scene coordinates.
- No indexical (`this`, `that`, `here`, `there`) appears without an accompanying perception (`AssessmentStages.unperceived_indexicals`).
- Train / validation / test splits are strictly disjoint (hash-partitioned or disjoint seeds + held-out combinations + MNIST train/test split).
- Scale: streaming generation with zero full-dataset materialization in RAM; default runs train on **thousands** of dynamic examples (`>= 2,000` episodes per run, configurable via `--examples`).

### 3.3 Dynamic Training Loop Requirements

- Uses only `BaseModel` / `InputSpace` / `Teacher` public paths — no hardcoded answers, no bypassing `InputSpace`, no poking internal concept tables to fabricate answers.
- Pure local learning (`noBackprop=true`, `sigmaPiCostCritic=true`).
- Calls `Assessment.open_assessed_operators(model.attention.control, certified_age)` when transitioning into post-echo STEM training (`>= 1.75` / `2.0`), and **must include spiral rehearsal of echo (`one word`, `recognise a form`, `echo`)** once `OperatorControl.answers_once()` flips from `True` to `False` so the newly opened generate walk (`surface`/`symbolize`/`interpret`/`bind`/`noun`/`verb`/`recall`) preserves Age `1.75` echo retention while learning grounded QA.
- Spiral review mixing earlier bands while advancing through later bands, with periodic `Sleep` consolidation and checkpoint save/reload verification.
- Reports per-band: `examples_seen`, `accuracy`, `chance_baseline`, `split` (`validation`/`test`), `words_per_second`, and `wall_seconds`.

## 4. Verification Requirements (for Codex)

1. Unit tests covering:
   - Generator invariants across `>= 1,000` streamed episodes per check (bounds, uniqueness, non-overlap, ground-truth consistency with frame coordinates, anti-luck contrast guarantee, zero unperceived indexicals, strict split disjointness).
   - Native `28×28` MNIST placement inside `32×32×1` (including offsets, when `data/MNIST/raw` is present).
   - Euclid geometry predicates (collinearity, intersection, parallelism, length, conditional motion `"if pixel one moves ..."`).
   - Dynamic trainer CLI / loop smoke run (small budget in unit test, plus real dynamic `>= 2,000`-example run logged in report).
2. Existing regression tests stay green (`test_teacher_gate.py`, `test_item16_scene.py`, `test_knowing_compaction.py`, `test_temporal_delay_foundation.py`, `test_indexical_prerequisites.py`, `test_doc_links.py`).
3. `make age_gate` exits `0`, prints `Age gate: model age is ... years`, and certifies `>= 1.75` (never lower `--min-age`).
4. `make speed_gate` passes `STEADY >= 290.98 w/s` with `0` program/MLX rebuilds.
5. No `xfail`, no `skip`, no fixed-seed shortcuts in production learning or test assertions.
