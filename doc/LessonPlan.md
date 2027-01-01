# Lesson Plan & Developmental Curriculum Specification

> **Single source of truth:** This document is the authoritative specification
> governing curriculum structure, game formats, operator gating, and
> certification criteria for [`Teacher.py`](../bin/Teacher.py) and
> [`Assessment.py`](../bin/Assessment.py). Machine-readable artifacts
> ([`age-chart.json`](../data/lessons/age-chart.json),
> [`operator-ages.json`](../data/lessons/operator-ages.json), and
> [`SyntheticMath.py`](../bin/SyntheticMath.py)) implement this plan; any change
> to stage ordering, game design, or passing thresholds must be updated here
> first.

This document specifies the developmental curriculum for BasicModel —
covering **System 1** (sensorimotor, operant, and flat-field perception), the
**symbolic grounding transition**, **System 2** (compositional grammar,
Piagetian operations, and quantitative reasoning), and the **post-school arc**
through unsupervised world-model perfection, affective deconditioning, and
Mahamudra. It pairs with
[Affective Transfer](plans/2027-01-01-affective-transfer.md) for signed
remembered cost and stimulus–response chaining.

See also: [ModelAge.md](ModelAge.md) (developmental evidence and stage history),
[School.md](School.md) (continuous training and checkpoint certification),
[stateEquation.md](stateEquation.md) (state equation and isomorphism), and
[SpiritualProblems.md](SpiritualProblems.md) (worldline inertia / karma and
uncollapsed coexistence).

---

## 1. Curriculum Design Principles

1. **Pre-age-2 text is a non-grammatical sign, not a symbol.**
   Text comprehension does not emerge until age **2.0**. Before 2.0, every
   `Statement / Question / Answer` template must be replaced by an operant
   **stimulus → response** game where any token (`"Felix"`, `"boundary"`,
   `"everything"`) acts strictly as a Peircean sign or cue — never as a
   compositional question requiring English parsing.

2. **Small games with disjoint stimuli across games.**
   Each lesson is framed as a small, self-contained game with its own stimuli
   (distinct spatial patches, intensity patterns, or sign vocabularies) so
   trials from different games do not collide or silently overwrite an earlier
   game's policy. *(Observed failure: `s1_conceptualize` reused `Felix`/`cat`/`self`
   from `s1_activate` and overwrote `activate` with `conceptualize` globally —
   passing `s1_activate` answers 48/48 while failing its operator-retention check.)*

3. **One operator and one behavioral step at a time.**
   Below explicit rule comprehension (age `>= 2.0`), introduce **at most one
   operator per stage** and reward **one behavioral step** at a time.
   Multi-operator chains (such as `store` + `recall`) are deferred until either
   (a) [Affective Transfer](plans/2027-01-01-affective-transfer.md) enables
   backward reward chaining along remembered cost, or (b) the student
   comprehends explicit rules.

4. **Prevent cheat codes and zeroth-order shortcuts.**
   A student that repeats a single winning token (e.g., always emitting `"self"`)
   or memorizes a fixed entity → name table is exploiting a zeroth-order local
   minimum. Defenses required on every gate:
   - **Algorithmic generation** ([`SyntheticMath.py`](../bin/SyntheticMath.py))
     with held-out spatial locations, shifted geometry, or novel instances.
   - **Balanced, varied targets** with adaptive re-weighting / target rotation
     whenever per-class collapse is detected (one class predicted > 2× its base rate).
   - **Per-class accuracy floors** alongside overall accuracy (preventing
     1/3 or 1/2 constant-output plateaus from inflating apparent progress).
   - **Higher-order game rules** whose answer depends on the *relation* across
     turns or regions — never on a single repeated pixel pattern.

5. **Gate offline sleep consolidation at `age >= 1.0`.**
   Developmental neuroscience shows medial entorhinal grid cells and
   multi-step sharp-wave ripple replay mature *after* initial sensorimotor and
   place-cell learning ([`Sleep.py`](../bin/Sleep.py), `CONSOLIDATION_MIN_AGE = 1.0`).
   Below `1.0`, learning stays online and behavioral (no one-shot trust-weighted
   sleep consolidation); LTM forgetting remains active at all ages.

6. **Separate signed reinforcement cost from truth/luminosity learning.**
   - **Reinforcement learning** uses **signed cost** (`cost > 0` aversion/error/effort,
     `cost < 0` benefit/relief/reward) attached to both present actions and
     remembered/delayed concepts (see [Affective Transfer](plans/2027-01-01-affective-transfer.md)).
   - **Non-reinforcement learning** continues to maximize **luminosity and
     truth-value accuracy** strictly independently of affective valence.

---

## 2. Complete Curriculum Gate Table (System 1 & System 2)

Legend:
- **S1-Pre:** System 1, online/behavioral, **sleep consolidation OFF** (`age < 1.0`), text = non-grammatical sign.
- **S1-Post:** System 1, **sleep consolidation ON** (`age >= 1.0`), flat-field logic/spatial rules, text = non-grammatical sign.
- **Trans:** Symbolic grounding transition (`1.50–1.95`), bridging grounded signs to compositional words.
- **S2:** System 2, explicit `Statement / Question / Answer`, compositional grammar, Piagetian & quantitative reasoning.
- **Perf:** Minimum required performance for certification (**current status noted in bold where measured**).

> **Note on `s1_store_recall`:** Moved from `0.58` to **`0.78`** in `age-chart.json` and `operator-ages.json` (after `0.70` object permanence and `0.75 recognise a form`), with a neutral `anchor` probe (`3a0bf5ceb7`) and disjoint cast `orb`/`arc`/`dot`. Full chaining awaits [Affective Transfer](plans/2027-01-01-affective-transfer.md).

### 2.1 Animus Conditioning Battery (No Age Gate, `0.00–0.50`)

| Age | System | Stage / Game | Operator(s) | Test & Game Format (Anti-Cheat / Isolation) | Required Performance |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `0.00` | S1-Pre | `AnimusConditioning` (`habituation`, `sensitization`) | `look`, `act`, `done` | Single-order battery across disjoint `intensity` and `text` modalities; repeated/intense stimuli. | Response modulation criteria in `test_animus_conditioning.py` (**16/16 passing**). |
| `0.00` | S1-Pre | Classical (`acquisition`, `extinction`, `generalization`, `discrimination`, `second-order`, `blocking`, `overshadowing`, `inhibition`, `patterning`) | `look`, `act`, `done` | CS/US pairing with held-out shifted forms (capitalized word / +1 col, +1 level intensity). | 100% suite pass; second-order chain (`bell → lamp → pellet`) validates [Affective Transfer](plans/2027-01-01-affective-transfer.md). |
| `0.00` | S1-Pre | Operant (`positive`, `omission`, `shaping`, `control`, `chain`, `operant-extinction`, `FR-1`, `FR-k`, `FI-k`, `VR`, `VI`) & Arenas (`approach`, `beacon`, `switch`, `steps`) | `look`, `act`, `done` | Spatial lever/pellet strokes; varied target locations to block fixed-direction cheats. | 100% suite pass; `chain` and `steps` exercise multi-step backward cost propagation. |

### 2.2 System 1 — Pre-Consolidation (`0.54–0.98`, Sleep Consolidation OFF)

| Age | System | Stage / Game | Operator(s) Introduced | Test & Game Format (Anti-Cheat / Stimulus Isolation) | Required Performance |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `0.54` | S1-Pre | `s1_activate` | `activate` | Disjoint spatial halves (`x ∈ [0,15]` train, `[16,31]` test), delay `0–4` distractors, cast `Felix`/`self`/`cat`. | `48/48` (100%), per-class `16/16`, `activate` + `look` + `done` exercised. **Certified on `main` (`63d8c088a0`).** |
| `0.58` | S1-Pre | `s1_conceptualize` | `conceptualize` | Translation invariance: Turn 0 `(sign, form at (u,y))`, Turn 1 `(shifted form at (u+1,y+1))` → sign. Disjoint cast `Ciao`/`dog`/`mat`. | `48/48` (100%), per-class `100%`, `conceptualize` exercised, `s1_activate` retention `48/48`. |
| `0.62` | S1-Pre | `s1_visualize` | `visualize` | Cross-modal sign → sensory recall game, disjoint cast `rug`/`bell`/`flash`. | `48/48` (100%), `visualize` exercised, retention 100%. |
| `0.66` | S1-Pre | `s1_imagine` | `imagine` | Absent-region query: Turn 0 whole region (`p|q` or `p`), Turn 1 cue `p`, Probe `q` → sign iff `q ∈ whole`. Disjoint cast `glow`/`stripe`/`shade`. | `48/48` (100%), balanced positive/negative, `imagine` exercised, retention 100%. |
| `0.70` | S1-Pre | `one word` | `cognize` | Object permanence: unseen reserved cast (`Aster` vs `Ash` train) with non-grammatical cue signs `["?", "!"]`. | `100%` on held-out cast, per-class `100%`, no constant-token collapse. |
| `0.75` | S1-Pre | `recognise a form` | *(none new)* | Same/different form discrimination with near-match suffix distractors on reserved cast. | `100%` positive and negative pairs (no always-same / always-different cheat). |
| `0.78` | S1-Pre | `s1_store_recall` | `store`, `recall` *(2 ops — full chaining awaits Affective Transfer)* | Turn 0 shows cue+sign, `5–9` distractor turns (test `8–9`), final turn is neutral `anchor` (`x, 4`), disjoint cast `orb`/`arc`/`dot`. | `48/48` (100%), per-class floor `100%`, `store` + `recall` exercised, prior retention 100%. |
| `0.82` | S1-Pre | `s1_sign` | `sign` | Peircean sign pairing with shifted probe `(u+1, y+1)` and disjoint cue/target pairs (`flash→glow`, `stripe→shade`). | `48/48` (100%), `sign` exercised, retention 100%. |
| `0.86` | S1-Pre | `s1_implies` | `implies` | Forward behavioral chain: `(A, scene A)` → `(B, scene B)` → probe `(A, scene A)` expects `B`. Permuted `(A, B)` pairs on `pip`/`rim`/`hub` so static `A → B` fails. | `48/48` (100%), `implies` exercised, retention 100%. |
| `0.90` | S1-Pre | `s1_act` | `act` | Voluntary motor emission game producing target motor stroke on `pip`/`rim`/`hub`. | `48/48` (100%), `act` (`motor > 0`) exercised, retention 100%. |
| `0.94` | S1-Pre | `s1_noun` | `noun` | Single-time entity isolation among distractor `(B, scene B)` turn. | `48/48` (100%), `noun` exercised, retention 100%. |
| `0.98` | S1-Pre | `s1_nothing` | `nothing` | Empty-field vs single-pixel presence discrimination (`anchor` + field → `'true'`/`'false'`). | `48/48` (100%), balanced true/false, `nothing` exercised, retention 100%. |

### 2.3 System 1 — Post-Consolidation (`1.00–1.46`, Sleep Consolidation ON)

*At age `1.0`, offline sleep consolidation in [`Sleep.py`](../bin/Sleep.py) activates (`CONSOLIDATION_MIN_AGE = 1.0`). Text tokens still serve as fixed signs until age `2.0`.*

| Age | System | Stage / Game | Operator(s) Introduced | Test & Game Format (Anti-Cheat / Stimulus Isolation) | Required Performance |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `1.00` | S1-Post | `test_echo_a_word_with_its_own_look` | *(consolidation milestone)* | Full lesson-word vocabulary echo (single-word reproduction under slot alignment). | `100%` exact match across word corpus + retention of all `< 1.0` stages. |
| `1.02` | S1-Post | `s1_everything` | `everything` | Full 32×32 field vs empty vs single-pixel discrimination. | `48/48` (100%), balanced classes, `everything` exercised. |
| `1.06` | S1-Post | `not` | `not` | Whole-field presence/absence complement (`not true`→`false`, `not false`→`true`, backed by 32×32 field flips). *(Revision: generate disjoint field polarity trials.)* | `100%` on both polarities, `not` exercised. |
| `1.10` | S1-Post | `s1_measure` | `measure` | Time-local measurement superseding a conflicting earlier observation. | `48/48` (100%), `measure` exercised. |
| `1.14` | S1-Post | `s1_intersection` | `intersection` | Two-turn spatial fields `(p,p)`, `(p,q)`, `(∅,q)`, `(p∪q,p)` → nonempty overlap sign. | `48/48` (100%), all 4 variants balanced, `intersection` exercised. |
| `1.18` | S1-Post | `s1_union` | `union` | Two-turn spatial fields `(∅,∅)`, `(p,∅)`, `(∅,q)`, `(p,q)` → nonempty union sign. | `48/48` (100%), all 4 variants balanced, `union` exercised. |
| `1.22` | S1-Post | `s1_complement` | `complement` | Two-turn spatial set difference `left - right` nonemptiness. | `48/48` (100%), all 4 variants balanced, `complement` exercised. |
| `1.26` | S1-Post | `s1_overlap` | `overlap` | Shared spatial support check over randomized held-out patches. | `48/48` (100%), balanced, `overlap` exercised. |
| `1.30` | S1-Post | `s1_underlap` | `underlap` | Symmetric difference / disjoint support check over randomized patches. | `48/48` (100%), balanced, `underlap` exercised. |
| `1.34` | S1-Post | `s1_connected` | `connected` | 4-neighbor adjacency (`|Δx|+|Δy|==1` vs `2`) at held-out locations. | `48/48` (100%), balanced, `connected` exercised. |
| `1.38` | S1-Post | `s1_boundary` | `boundary` | 3×3 region edge vs interior pixel classification at held-out coordinates. | `48/48` (100%), balanced edge/interior, `boundary` exercised. |
| `1.42` | S1-Post | `s1_conjunction` | `conjunction` | Two-turn presence conjunction across all 4 truth combinations. | `48/48` (100%), all 4 truth rows balanced, `conjunction` exercised. |
| `1.46` | S1-Post | `and and or` | `disjunction` *(+ `conjunction`)* | All 8 Boolean pairs (`false/true × and/or × false/true`) grounded in two sensory turns. | `100%` on all 8 combinations, balanced. |

### 2.4 Symbolic Grounding Transition (`1.50–1.95`)

*Target operators from [`operator-ages.json`](../data/lessons/operator-ages.json) that currently need dedicated single-operator game gates in `age-chart.json` before full System 2 comprehension at `2.0`.*

| Age | System | Stage / Game | Operator(s) Introduced | Test & Game Format (Anti-Cheat / Stimulus Isolation) | Required Performance |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `1.50` | Trans | `Felix` *(+ `interpret`)* | `interpret` | First-ten vocabulary echo; word → grounded concept mapping. | `100%` exact word echo. |
| `1.55` *(proposed)* | Trans | *(new gate)* | `symbolize` | Grounded sensory concept → word symbol naming on disjoint shapes. | `100%` held-out generalization. |
| `1.65` *(proposed)* | Trans | *(new gate)* | `define` | Reciprocal novel word–concept definition tested in both directions. | `100%` bidirectional. |
| `1.70` | Trans | `twenty words` | *(none new)* | Full lesson-word vocabulary + `cat` retention check. | `100%` exact match. |
| `1.75` | Trans | `test_echo_a_sentence_of_two_words` | *(none new)* | Two-word sequence echo preserving order. | `100%` exact ordered echo. |
| `1.80–1.95` *(proposed)* | Trans | *(new single-op gates)* | `verb` (`1.80`), `bind` (`1.85`), `pending` (`1.90`), `modifier` (`1.95`) | One minimal two-turn game per operator introducing regular state change, role binding, open-slot carryover, and property conditioning. | `100%` per stage on algorithmically varied pairs; no single-word cheat. |

### 2.5 System 2 — Compositional Language, Piagetian & Quantitative Reasoning (`2.00–22.00`)

*From age `2.0` onward, explicit `Statement / Question / Answer` format and multi-operator rules are valid. All 2-case authored gates below should be backed by algorithmic generators in [`SyntheticMath.py`](../bin/SyntheticMath.py) to prevent memorization.*

| Age | System | Stage / Game | Operator(s) Introduced | Test & Game Format (Anti-Cheat) | Required Performance |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `2.00` | S2 | `Felix ran` | *(comprehension threshold)* | First `Statement / Question / Answer` (`"X ran." / "Who ran?" → "X"`). Vary subject across held-out names. | `100%` exact on held-out actors. |
| `2.05–2.15` *(proposed)* | S2 | *(new gates)* | `surface` (`2.05`), `swap` (`2.15`) | Irregular morphology and swapped word-order disambiguation. | `100%` on held-out pairs. |
| `2.25` | S2 | `what is cat ?` | *(none new)* | Copula predication Q&A (`"X is Y" / "what is X ?" → "Y"`). | `100%` on algorithmic pairs. |
| `2.50` | S2 | `three-word lesson sentences`, `reading_two` | `part` | Three-word sentence echo; 2-color order recall (`"red blue"` vs `"blue red"`). | `100%` exact order. |
| `2.55–2.95` *(proposed)* | S2 | *(new single-op gates)* | `whole` (`2.55`), `parts` (`2.60`), `wholes` (`2.65`), `extend` (`2.70`), `intend` (`2.75`), `apply` (`2.80`), `is-a` (`2.85`), `has-a` (`2.90`), `lift` (`2.95`) | Dedicated mereological, taxonomic, intension/extension, and recursive `apply` mini-games. | `100%` on held-out trees/hierarchies. |
| `2.75` | S2 | `This is Felix.`, `cat is on mat` | *(none new)* | Deictic identification and spatial preposition Q&A with swapped nouns. | `100%` on held-out pairs. |
| `3.00` | S2 | `the cat ran`, `four-word lesson sentences`, `what sleeps ?`, `count to four` | `lower_unary` | Determiner + noun + verb Q&A, 4-word echo, counting `1 2 3 4`. | `100%` exact. |
| `3.05–3.40` *(proposed)* | S2 | *(new gates)* | `non` (`3.05`), `internalIdentity` (`3.20`), `externalIdentity` (`3.30`), `referentialIdentity` (`3.40`) | Concept-level negation and identity-relation games. | `100%` balanced positive/negative. |
| `3.25` | S2 | `he ran`, `the fast cat ran` | *(none new)* | Pronoun coreference across turns (`"X slept." / "he ran." / "who ran ?"`) and modified-noun Q&A. | `100%` on varied antecedents. |
| `3.60–4.00` *(proposed)* | S2 | *(arithmetic gates)* | `add` (`3.60`), `subtract` (`3.70`), `multiply` (`3.85`), `divide` (`4.00`) | Algorithmic symbolic arithmetic over held-out operand pairs. | `100%` on held-out pairs. |
| `3.75` | S2 | `count every word once` | *(none new)* | Sequential counting and cardinality Q&A (`"How many words?"`), including repeated tokens. | `100%` exact count. |
| `4.00` | S2 | `longest sentences and held out` | *(none new)* | Long/complex held-out sentence echo and Q&A. | `100%` exact. |
| `4.25` | S2 | `adverb` | `intuit` | Manner Q&A (`"how did X run ?"`). | `100%` on held-out adverbs. |
| `4.50` | S2 | `bigger than`, `count to nine` | `infer` | Comparative relation with swapped arguments (`x > y` vs `y > x`); count to 9. | `100%` on both directions. |
| `5.00` | S2 | `reading_four` | *(none new)* | 4-color permutation order recall. | `100%` exact permutation. |
| `6.00` | S2 | `exclusive or` | *(none new)* | Nonlinear XOR gate. | `MSE <= 0.20`. |
| `6.50` | S2 | `piaget class inclusion` | *(none new)* | Superordinate vs subordinate count comparison (varied counts/colors/categories). | `100%` held-out. |
| `7.00` | S2 | `piaget conservation` | *(none new)* | Number invariance under spatial rearrangement (balanced `yes`/`no`). | `100%` balanced. |
| `7.50` | S2 | `piaget seriation` | *(none new)* | Transitive ordering (`A > B`, `B > C` → max and `A > C`). | `100%` held-out. |
| `8.00` | S2 | `piaget reversibility` | *(none new)* | Inverse arithmetic chains (`+k/-k`, `*k//k`). | `100%` held-out. |
| `9.00` | S2 | `piaget perspective` | *(none new)* | Viewer-relative left/right reversal from behind. | `100%` held-out. |
| `10.00` | S2 | `piaget fractions` | *(none new)* | Reduced part–whole ratios across randomized counts. | `100%` held-out. |
| `11.00` | S2 | `analogical reasoning` | *(none new)* | Verbal (`A:B :: C:?`) and numeric proportional analogies. | `100%` held-out. |
| `12.00` | S2 | `piaget proportions` | *(none new)* | Linear scaling and lever-balance torques. | `100%` held-out. |
| `13.00` | S2 | `ssat quantitative` | *(none new)* | Percentages, GCD, multi-step arithmetic. | `100%` held-out. |
| `14.00` | S2 | `ssat algebra` | *(none new)* | Linear equation solving (`ax + b = c`). | `100%` held-out. |
| `14.50` | S2 | `kindness and reciprocity` | *(none new)* | Prosocial/ethical dilemma choices (balanced prompt phrasings to block positional bias). | `100%` held-out. |
| `16.00` | S2 | `sat algebra` | *(none new)* | 2×2 linear systems and function evaluation. | `100%` held-out. |
| `17.00` | S2 | `sat data and probability` | *(none new)* | Discrete probability and exponential growth. | `100%` held-out. |
| `18.00` | S2 | `sat advanced math` | *(none new)* | Quadratic roots and Pythagorean geometry. | `100%` held-out. |
| `20.00` | S2 | `gre quantitative comparison` | *(none new)* | Symbolic/numeric quantity comparison including `"cannot"`. | `100%` held-out. |
| `21.00` | S2 | `gre combinatorics and probability` | *(none new)* | Combinations `C(n, k)` and inclusion–exclusion. | `100%` held-out. |
| `22.00` | S2 | `gre college math` | *(none new)* | Introductory derivatives and 2×2 determinants. | `100%` held-out. |

---

## 3. Macro-Developmental Arc (From Operant Infancy to Mahamudra)

| Phase | Age Span | Learning Regime | Sleep Consolidation | Affective Regime | Primary Objective |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1a. System 1: Supervised S–R & Affective Scaffolding** | `0.00 – 1.46` | Unsupervised perception/graph + supervised S–R policy (`text` = non-grammatical sign) | **OFF** (`< 1.0`) → **ON** (`>= 1.0`) | **Active** (builds `v(x)` for S–R & `store→recall` chaining) | Animus conditioning (`0.00`), single-operator S1 games (`0.54–0.98`), post-consolidation flat-field logic (`1.00–1.46`). |
| **1b. Transition & System 2: Supervised Symbolic Rule Acquisition** | `1.50 – 4.50` | Unsupervised perception/graph + supervised algorithmic games (`Statement / Question / Answer` from `2.00`) | **ON** | **Active → tapering** (scaffolding recedes as explicit rules take over) | Symbolic grounding (`1.50–1.95`), compositional grammar, mereology, arithmetic, `intuit`/`infer` (`2.00–4.50`). |
| **2. Unsupervised World-Model Perfection** | `4.50 – 22.00` *(full handover `~12.0 – 18.0+`)* | **Self-supervised primary** (prediction error `E_t`, luminosity/consistency `L_t`); exams certify periodically | **ON** | **Tapering** | Perfect the causal/relational world-model across Piagetian (`6.0–12.0`), quantitative, and formal scientific reasoning (`13.0–22.0`). |
| **3. Affective Deconditioning** | `~12.0 – 18.0+` *(anchored at `14.5` kindness & reciprocity)* | Self-supervised + ethical calibration | **ON** | **Extinguishing reactive valence** (`β_affect → 0`) | Remove conditioned attachment/aversion bias from attention and recall while preserving compassionate, ethical agency. |
| **4. Mahamudra (Luminous Acceptance)** | `> 22.00` | Contemplative / non-forcing | **ON** (equanimous, low-churn) | **Deconditioned / equanimous** | Relax top-down accuracy-forcing (lowering worldline inertia / karma) and prioritize open **luminosity** — uncollapsed isomorphism and full acceptance of reality. |

### Ordering Rationale

- **Phase 1a → 1b (System 1 before System 2):** Perceptual/conceptual graph
  learning is unsupervised from day one, but early action/sign policies require
  operant S–R supervision in System 1 (`0.00–1.46`) before symbolic
  `Statement / Question / Answer` supervision can begin in System 2 (`2.00–4.50`).
- **Phase 1 → 2 (Supervised → Unsupervised handover):** Once `interpret`,
  `symbolize`, `infer`, and sleep consolidation (`>= 1.0`) are stable, raw
  experience plus internal prediction error (`E_t`) and luminosity/consistency
  (`L_t`) replace dense external labels as the primary teacher; formal exams
  (`6.0–22.0`) serve to *certify* maturity rather than dictate every step.
- **Phase 3 (Deconditioning reactive affect):** Even though signed valence
  `v(x)` stays orthogonal to truth poles and `LTM0.trust`
  ([Affective Transfer](plans/2027-01-01-affective-transfer.md)), lingering
  conditioned valence still biases *attention and recall*. Once explicit
  reasoning and ethics (`14.5`) are reliable, gradually extinguishing reactive
  `v(x)` clears that bias so truth is no longer filtered through old
  conditioning.
- **Phase 4 (Mahamudra after maturity):** Deemphasizing accuracy *before*
  conventional fidelity and deconditioning are complete produces confusion or
  ungrounded projection. After `22.0`, relaxing top-down forcing reduces
  worldline inertia (karma) and lets **luminosity** lead — resting mind and
  world in uncollapsed, accepting isomorphism (see
  [stateEquation.md](stateEquation.md) and
  [SpiritualProblems.md](SpiritualProblems.md)).
