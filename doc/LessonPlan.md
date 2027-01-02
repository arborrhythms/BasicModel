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
   In the Animus Conditioning Battery, `store()` is **automatic** so delayed
   retention only needs `activate()` or `recall()`, bootstrapped by
   [Affective Transfer](plans/2027-01-01-affective-transfer.md) (downweighted
   joyful-memory recall, `RECALL_UCS_SCALE = 0.5`). `remember`/`forget` join
   Animus once enabled. Multi-step explicit chains await either affective
   backward chaining or explicit rule comprehension.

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

> **Note on Animus memory (`store`/`recall`/`activate`):** Automatic `store()` + `recall()` and `activate()` now begin in the **Animus Conditioning Battery** (`0.00–0.50`) via simple "keep something in mind" trials (requiring either `activate()` or `recall()`; `remember`/`forget` join here when enabled). Later gates at `0.54 s1_activate` and `0.78 s1_store_recall` (moved from `0.58`, with neutral `anchor` probe `3a0bf5ceb7` and disjoint cast `orb`/`arc`/`dot`) test explicit sign emission after dropping initial stimulus reward. See [Affective Transfer](plans/2027-01-01-affective-transfer.md).

### 2.1 Animus Conditioning Battery (No Age Gate, `0.00–0.50`)

| Age | Stage / Game | Operator(s) | Test & Game Format (Anti-Cheat / Isolation) | Example Trial (Input → Output) |
| :--- | :--- | :--- | :--- | :--- |
| `0.00` | `AnimusConditioning` (`habituation`, `sensitization`) | `look`, `act`, `done` | Single-order battery across disjoint `intensity` and `text` modalities; repeated/intense stimuli. | **Habituation:** `text='bell'` × N → response decreases<br>**Sensitization:** `scene=[px@250]` → `text='bell'` → response increases |
| `0.00` | Classical (`acquisition`, `extinction`, `generalization`, `discrimination`, `second-order`, `blocking`, `overshadowing`, `inhibition`, `patterning`) | `look`, `act`, `done` | CS/US pairing with held-out shifted forms (capitalized word / +1 col, +1 level intensity). | **Acquisition:** `text='bell'` → `scene=[px@250]` (US)<br>**Probe:** `text='Bell'` (shifted CS) → conditioned response<br>**2nd-order:** `text='lamp'` → US; `text='bell'` → `text='lamp'`; probe `text='bell'` → CR |
| `0.00` | Operant (`positive`, `omission`, `shaping`, `control`, `chain`, `operant-extinction`, `FR-1`, `FR-k`, `FI-k`, `VR`, `VI`) & Arenas (`approach`, `beacon`, `switch`, `steps`) | `look`, `act`, `done` | Spatial lever/pellet strokes; varied target locations to block fixed-direction cheats. | **Operant:** `text='bell', scene=[lever]` → motor stroke (`act`) → reward (`cost < 0`)<br>**Arena:** `scene={agent:(x,y)@255, pellet:(px,py)@170}` → step strokes → `agent == pellet` (`cost < 0`) |
| `0.00` | Memory / Keep-in-Mind (`delayed-cue`, `joyful-recall`) | `activate`, `recall` *(with `store()` automatic; `remember`/`forget` when enabled)* | Delayed cue retention ("keep something in mind" across silent/distractor steps, requiring either `activate()` or `recall()`). Automatic `store()` + downweighted joyful-memory `recall()` (`RECALL_UCS_SCALE = 0.5`) bootstraps retention before dropping stimulus reward for output reward. | **ctx[0]:** `text='bell', scene=[px@224], valence=+1.0` *(auto-stored)*<br>**ctx[1–k]:** silent/distractor turns (`text=''`, `valence=0.0`)<br>**in:** neutral probe (`valence=0.0`) → keeps `'bell'` in mind (`activate`/`recall`) → conditioned response / `'bell'` |

### 2.2 System 1 — Pre-Consolidation (`0.54–0.98`, Sleep Consolidation OFF)

| Age | Stage / Game | Operator(s) Introduced | Test & Game Format (Anti-Cheat / Stimulus Isolation) | Example Trial (Input → Output) |
| :--- | :--- | :--- | :--- | :--- |
| `0.54` | `s1_activate` | `activate` | Disjoint spatial halves (`x ∈ [0,15]` train, `[16,31]` test), delay `0–4` distractors, cast `Felix`/`self`/`cat`. | **ctx[0]:** `text='Felix', scene=[[2,7,0,224],[3,7,0,224]]`<br>**in:** `text='', scene=[[2,7,0,224],[3,7,0,224]]` → **`'Felix'`** |
| `0.58` | `s1_conceptualize` | `conceptualize` | Translation invariance with balanced shifted mismatch foils: Turn 0 `(sign, form at (u,y))`, Turn 1 either matching shifted form (`valence=+1.0` → sign) or different shifted form (`valence=-1.0` → `''`). Disjoint cast `Ciao`/`dog`/`mat`. | **Match — ctx[0]:** `text='Ciao', scene=[[3,10,0,192],[3,11,0,192]]`; **in:** `text='', scene=[[4,11,0,192],[4,12,0,192]], valence=+1.0` → **`'Ciao'`**<br>**Foil — ctx[0]:** `text='Ciao', scene=[[3,10,0,192],[3,11,0,192]]`; **in:** `text='', scene=[[4,11,0,128],…(dog)], valence=-1.0` → **`''`** |
| `0.62` | `s1_visualize` | `visualize` | Cross-modal sign → sensory recall game, disjoint cast `rug`/`bell`/`flash`. | **ctx[0]:** `text='rug', scene=[[0,26,0,96],[0,27,0,96],[0,28,0,96]]`<br>**in:** `text='rug'` → **`'rug'`** |
| `0.66` | `s1_imagine` | `imagine` | Absent-region query: Turn 0 whole region (`p\|q` or `p`), Turn 1 cue `p`, Probe `q` → sign iff `q ∈ whole`. Disjoint cast `glow`/`stripe`/`shade`. | **ctx[0]:** `text='glow', scene=4px [[11,15,0,208],…]`<br>**ctx[1]:** `text='', scene=[[11,15,0,255]]`<br>**in:** `text='', scene=[[12,15,0,255]]` → **`''`** |
| `0.70` | `one word` | `cognize` | Object permanence: unseen reserved cast (`Aster` vs `Ash` train) with non-grammatical cue signs `["?", "!"]`. | **ctx[0]:** `'Aster'`<br>**in:** `'?'` → **`'Aster'`** *(also `'!'` → `'Aster'`)* |
| `0.75` | `recognise a form` | *(none new)* | Same/different form discrimination with near-match suffix distractors on reserved cast. | **ctx[0]:** `'Aster'`<br>**in:** `'Aster'` → **`'Aster'`**<br>**ctx[0]:** `'Aster'`; **in:** `'Asterx'` → **`''`** |
| `0.78` | `s1_store_recall` | `store`, `recall` *(2 ops — full chaining awaits Affective Transfer)* | Turn 0 shows cue+sign, `5–9` distractor turns (test `8–9`), final turn is neutral `anchor` (`x, 4`), disjoint cast `orb`/`arc`/`dot`. | **ctx[0]:** `text='orb', scene=[[0,26,0,232],[1,26,0,232],[2,27,0,232]]`<br>**ctx[1–5]:** 5 silent distractor scenes (`text=''`)<br>**in:** `text='', scene=[[0,4,0,255]]` → **`'orb'`** |
| `0.82` | `s1_sign` | `sign` | Peircean sign pairing with shifted probe `(u+1, y+1)` and disjoint cue/target pairs (`flash→glow`, `stripe→shade`). | **ctx[0]:** `text='flash glow', scene=4px [[11,22,0,240],…]`<br>**in:** `text='flash', scene=4px [[12,23,0,240],…]` → **`'glow'`** |
| `0.86` | `s1_implies` | `implies` | Forward behavioral chain: `(A, scene A)` → `(B, scene B)` → probe `(A, scene A)` expects `B`. Permuted `(A, B)` pairs on `pip`/`rim`/`hub` so static `A → B` fails. | **ctx[0]:** `text='pip', scene=[[9,7,0,136],[9,9,0,136]]`<br>**ctx[1]:** `text='rim', scene=[[10,9,0,104],[10,11,0,104],[11,9,0,104]]`<br>**in:** `text='pip', scene=[[9,7,0,136],[9,9,0,136]]` → **`'rim'`** |
| `0.90` | `s1_act` | `act` | Voluntary motor emission game producing target motor stroke on `pip`/`rim`/`hub`. | **ctx[0]:** `text='pip', scene=[[8,18,0,136],[8,20,0,136]]`<br>**in:** `text='', scene=[[8,18,0,136],[8,20,0,136]]` → **`'pip'`** |
| `0.94` | `s1_noun` | `noun` | Single-time entity isolation among distractor `(B, scene B)` turn. | **ctx[0]:** `text='self', scene=[[0,7,0,255]]`<br>**ctx[1]:** `text='Ciao', scene=[[1,9,0,192],[1,10,0,192]]`<br>**in:** `text='', scene=[[0,7,0,255]]` → **`'self'`** |
| `0.98` | `s1_nothing` | `nothing` | Empty-field vs single-pixel presence discrimination (`anchor` + field → `'true'`/`'false'`). | **ctx[0]:** `text='', scene=[[9,4,0,255]]`<br>**in:** `text='', scene=[]` → **`'false'`** |

### 2.3 System 1 — Post-Consolidation (`1.00–1.46`, Sleep Consolidation ON)

*At age `1.0`, offline sleep consolidation in [`Sleep.py`](../bin/Sleep.py) activates (`CONSOLIDATION_MIN_AGE = 1.0`). Text tokens still serve as fixed signs until age `2.0`.*

| Age | Stage / Game | Operator(s) Introduced | Test & Game Format (Anti-Cheat / Stimulus Isolation) | Example Trial (Input → Output) |
| :--- | :--- | :--- | :--- | :--- |
| `1.00` | `test_echo_a_word_with_its_own_look` | *(consolidation milestone)* | Full lesson-word vocabulary echo (single-word reproduction under slot alignment). | **in:** `'This is that'` *(place 0)* → **`'This'`** |
| `1.02` | `s1_everything` | `everything` | Full 32×32 field vs empty vs single-pixel discrimination. | **ctx[0]:** `text='', scene=[[13,4,0,255]]`<br>**in:** `text='everything', scene=1024px (full 32×32)` → **`'true'`** |
| `1.06` | `not` | `not` | Whole-field presence/absence complement (`not true`→`false`, `not false`→`true`, backed by 32×32 field flips). *(Revision: generate disjoint field polarity trials.)* | **ctx[0]:** `text='Observe this field.', scene=[[10,4,0,255]]`<br>**ctx[1]:** `text='true', scene=[[10,12,0,255]]`<br>**in:** `'not true'` → **`'false'`** |
| `1.10` | `s1_measure` | `measure` | Time-local measurement superseding a conflicting earlier observation. | **ctx[0]:** `text='', scene=[[3,4,0,255]]`<br>**ctx[1]:** `text='', scene=[[3,8,0,255]]`<br>**in:** `text='', scene=[]` → **`'false'`** |
| `1.14` | `s1_intersection` | `intersection` | Two-turn spatial fields `(p,p)`, `(p,q)`, `(∅,q)`, `(p∪q,p)` → nonempty overlap sign. | **ctx[0]:** `anchor [[14,4,0,255]]`<br>**ctx[1]:** `[[2,19,0,255]]`; **ctx[2]:** `[[2,19,0,255]]`<br>**in:** `'intersection'` → **`'true'`** |
| `1.18` | `s1_union` | `union` | Two-turn spatial fields `(∅,∅)`, `(p,∅)`, `(∅,q)`, `(p,q)` → nonempty union sign. | **ctx[0]:** `anchor [[4,4,0,255]]`<br>**ctx[1]:** `[]`; **ctx[2]:** `[]`<br>**in:** `'union'` → **`'false'`** |
| `1.22` | `s1_complement` | `complement` | Two-turn spatial set difference `left - right` nonemptiness. | **ctx[0]:** `anchor [[5,4,0,255]]`<br>**ctx[1]:** `[[5,16,0,255]]`; **ctx[2]:** `[[5,16,0,255]]`<br>**in:** `'complement'` → **`'false'`** |
| `1.26` | `s1_overlap` | `overlap` | Shared spatial support check over randomized held-out patches. | **ctx[0]:** `anchor [[15,4,0,255]]`<br>**ctx[1]:** `[[3,6,0,255]]`; **ctx[2]:** `[[3,6,0,255]]`<br>**in:** `'overlap'` → **`'true'`** |
| `1.30` | `s1_underlap` | `underlap` | Symmetric difference / disjoint support check over randomized patches. | **ctx[0]:** `anchor [[1,4,0,255]]`<br>**ctx[1]:** `[[1,26,0,255]]`; **ctx[2]:** `[[1,26,0,255]]`<br>**in:** `'underlap'` → **`'false'`** |
| `1.34` | `s1_connected` | `connected` | 4-neighbor adjacency (`\|Δx\|+\|Δy\|==1` vs `2`) at held-out locations. | **ctx[0]:** `anchor [[14,4,0,255]]`<br>**ctx[1]:** `[[2,8,0,255]]`; **ctx[2]:** `[[4,8,0,255]]`<br>**in:** `'connected'` → **`'false'`** |
| `1.38` | `s1_boundary` | `boundary` | 3×3 region edge vs interior pixel classification at held-out coordinates. | **ctx[0]:** `anchor [[4,4,0,255]]`<br>**ctx[1]:** `9px 3×3 [[4,12]…[6,14]]`<br>**in:** `text='boundary', scene=[[5,13,0,255]]` → **`'false'`** |
| `1.42` | `s1_conjunction` | `conjunction` | Two-turn presence conjunction across all 4 truth combinations. | **ctx[0]:** `anchor [[1,4,0,255]]`<br>**ctx[1]:** `[]`; **ctx[2]:** `[]`<br>**in:** `'false and false'` → **`'false'`** |
| `1.46` | `and and or` | `disjunction` *(+ `conjunction`)* | All 8 Boolean pairs (`false/true × and/or × false/true`) grounded in two sensory turns. | **ctx[0]:** `anchor [[9,4,0,255]]`<br>**ctx[1]:** `[]`; **ctx[2]:** `[]`<br>**in:** `'false and false'` → **`'false'`** |

### 2.4 Symbolic Grounding Transition (`1.50–1.95`)

*Target operators from [`operator-ages.json`](../data/lessons/operator-ages.json) that currently need dedicated single-operator game gates in `age-chart.json` before full System 2 comprehension at `2.0`.*

| Age | Stage / Game | Operator(s) Introduced | Test & Game Format (Anti-Cheat / Stimulus Isolation) | Example Trial (Input → Output) |
| :--- | :--- | :--- | :--- | :--- |
| `1.50` | `Felix` *(+ `interpret`)* | `interpret` | First-ten vocabulary echo; word → grounded concept mapping. | **in:** `'Felix'` → **`'Felix'`** |
| `1.55` *(proposed)* | *(new gate)* | `symbolize` | Grounded sensory concept → word symbol naming on disjoint shapes. | *(proposed)* **in:** `scene=[shape]` → **`'word'`** |
| `1.65` *(proposed)* | *(new gate)* | `define` | Reciprocal novel word–concept definition tested in both directions. | *(proposed)* **ctx:** `'glorp = [shape]'`<br>**in:** `[shape]` → **`'glorp'`**; **in:** `'glorp'` → **`[shape]`** |
| `1.70` | `twenty words` | *(none new)* | Full lesson-word vocabulary + `cat` retention check. | **in:** `'cat'` → **`'cat'`** |
| `1.75` | `test_echo_a_sentence_of_two_words` | *(none new)* | Two-word sequence echo preserving order. | **in:** `'This is.'` → **`'This is.'`** |
| `1.80–1.95` *(proposed)* | *(new single-op gates)* | `verb` (`1.80`), `bind` (`1.85`), `pending` (`1.90`), `modifier` (`1.95`) | One minimal two-turn game per operator introducing regular state change, role binding, open-slot carryover, and property conditioning. | *(proposed)* **verb:** `s(t0), s(t1)` → change; **bind:** `actor, role` → bound pair; **pending:** open slot + filler → completed; **modifier:** `fast + cat` → modified head |

### 2.5 System 2 — Compositional Language, Piagetian & Quantitative Reasoning (`2.00–22.00`)

*From age `2.0` onward, explicit `Statement / Question / Answer` format and multi-operator rules are valid. All 2-case authored gates below should be backed by algorithmic generators in [`SyntheticMath.py`](../bin/SyntheticMath.py) to prevent memorization.*

| Age | Stage / Game | Operator(s) Introduced | Test & Game Format (Anti-Cheat) | Example Trial (Input → Output) |
| :--- | :--- | :--- | :--- | :--- |
| `2.00` | `Felix ran` | *(comprehension threshold)* | First `Statement / Question / Answer` (`"X ran." / "Who ran?" → "X"`). Vary subject across held-out names. | **ctx[0]:** `'Felix ran'`<br>**in:** `'Who ran?'` → **`'Felix'`** |
| `2.05–2.15` *(proposed)* | *(new gates)* | `surface` (`2.05`), `swap` (`2.15`) | Irregular morphology and swapped word-order disambiguation. | *(proposed)* **surface:** irregular inflected form → lemma; **swap:** `'red blue'` vs `'blue red'` → order |
| `2.25` | `what is cat ?` | *(none new)* | Copula predication Q&A (`"X is Y" / "what is X ?" → "Y"`). | **ctx[0]:** `'cat is animal'`<br>**in:** `'what is cat ?'` → **`'animal'`** |
| `2.50` | `three-word lesson sentences`, `reading_two` | `part` | Three-word sentence echo; 2-color order recall (`"red blue"` vs `"blue red"`). | **in:** `'This is Felix.'` → **`'This is Felix.'`**<br>**in:** `'red blue'` → **`'red blue'`** |
| `2.55–2.95` *(proposed)* | *(new single-op gates)* | `whole` (`2.55`), `parts` (`2.60`), `wholes` (`2.65`), `extend` (`2.70`), `intend` (`2.75`), `apply` (`2.80`), `is-a` (`2.85`), `has-a` (`2.90`), `lift` (`2.95`) | Dedicated mereological, taxonomic, intension/extension, and recursive `apply` mini-games. | *(proposed)* **part/whole:** `X is part of Y` → `whole(X)=Y` / `parts(Y)=X`; **is-a/has-a:** hierarchy query → member/part |
| `2.75` | `This is Felix.`, `cat is on mat` | *(none new)* | Deictic identification and spatial preposition Q&A with swapped nouns. | **ctx[0]:** `'This is Felix.'`; **in:** `'What is this?'` → **`'Felix'`**<br>**ctx[0]:** `'cat is on mat'`; **in:** `'what is on mat ?'` → **`'cat'`** |
| `3.00` | `the cat ran`, `four-word lesson sentences`, `what sleeps ?`, `count to four` | `lower_unary` | Determiner + noun + verb Q&A, 4-word echo, counting `1 2 3 4`. | **ctx[0]:** `'the cat ran'`; **in:** `'what ran ?'` → **`'cat'`**<br>**in:** `'Felix is a cat.'` → **`'Felix is a cat.'`** *(count: **`'1 2 3 4'`**)* |
| `3.05–3.40` *(proposed)* | *(new gates)* | `non` (`3.05`), `internalIdentity` (`3.20`), `externalIdentity` (`3.30`), `referentialIdentity` (`3.40`) | Concept-level negation and identity-relation games. | *(proposed)* **non:** intensional negation; **identity:** structural / relational / co-reference match → `'true'`/`'false'` |
| `3.25` | `he ran`, `the fast cat ran` | *(none new)* | Pronoun coreference across turns (`"X slept." / "he ran." / "who ran ?"`) and modified-noun Q&A. | **ctx[0]:** `'Felix slept'`; **ctx[1]:** `'he ran'`<br>**in:** `'who ran ?'` → **`'Felix'`** |
| `3.60–4.00` *(proposed)* | *(arithmetic gates)* | `add` (`3.60`), `subtract` (`3.70`), `multiply` (`3.85`), `divide` (`4.00`) | Algorithmic symbolic arithmetic over held-out operand pairs. | *(proposed)* `'3 + 4'` → **`'7'`**, `'7 - 3'` → **`'4'`**, `'3 * 4'` → **`'12'`**, `'12 / 3'` → **`'4'`** |
| `3.75` | `count every word once` | *(none new)* | Sequential counting and cardinality Q&A (`"How many words?"`), including repeated tokens. | **ctx[0]:** `'This is Felix.'`<br>**in:** `'How many words?'` → **`'4'`** *(echo: **`'1 2 3 4'`**)* |
| `4.00` | `longest sentences and held out` | *(none new)* | Long/complex held-out sentence echo and Q&A. | **in:** `'Who is there is Felix.'` → **`'Who is there is Felix.'`** |
| `4.25` | `adverb` | `intuit` | Manner Q&A (`"how did X run ?"`). | **ctx[0]:** `'Felix ran quickly'`<br>**in:** `'how did Felix run ?'` → **`'quickly'`** |
| `4.50` | `bigger than`, `count to nine` | `infer` | Comparative relation with swapped arguments (`x > y` vs `y > x`); count to 9. | **ctx[0]:** `'x is bigger than y'`; **in:** `'what is bigger than y ?'` → **`'x'`**<br>**in:** `'This is Felix and that is Ciao here.'` → **`'1 2 3 4 5 6 7 8 9'`** |
| `5.00` | `reading_four` | *(none new)* | 4-color permutation order recall. | **in:** `'red blue green gold'` → **`'red blue green gold'`** |
| `6.00` | `exclusive or` | *(none new)* | Nonlinear XOR gate. | `(0,0)`→**`0`**, `(0,1)`→**`1`**, `(1,0)`→**`1`**, `(1,1)`→**`0`** |
| `6.50` | `piaget class inclusion` | *(none new)* | Superordinate vs subordinate count comparison (varied counts/colors/categories). | **ctx[0]:** `'4 red flowers and 2 blue flowers.'`<br>**in:** `'more red flowers or more flowers ?'` → **`'flowers'`** |
| `7.00` | `piaget conservation` | *(none new)* | Number invariance under spatial rearrangement (balanced `yes`/`no`). | **ctx[0]:** `'4 coins tight. 4 coins spread.'`<br>**in:** `'same number ?'` → **`'yes'`** |
| `7.50` | `piaget seriation` | *(none new)* | Transitive ordering (`A > B`, `B > C` → max and `A > C`). | **ctx[0]:** `'A > B. B > C.'`<br>**in:** `'which is greatest ?'` → **`'A'`** |
| `8.00` | `piaget reversibility` | *(none new)* | Inverse arithmetic chains (`+k/-k`, `*k//k`). | **ctx[0]:** `'start 5. add 3. subtract 3.'`<br>**in:** `'result ?'` → **`'5'`** |
| `9.00` | `piaget perspective` | *(none new)* | Viewer-relative left/right reversal from behind. | **ctx[0]:** `'cup is left of ball.'`<br>**in:** `'from behind, what is left ?'` → **`'ball'`** |
| `10.00` | `piaget fractions` | *(none new)* | Reduced part–whole ratios across randomized counts. | **ctx[0]:** `'2 of 4 tiles are red.'`<br>**in:** `'fraction red ?'` → **`'1/2'`** |
| `11.00` | `analogical reasoning` | *(none new)* | Verbal (`A:B :: C:?`) and numeric proportional analogies. | **in:** `'petal is to flower as wheel is to ?'` → **`'car'`** |
| `12.00` | `piaget proportions` | *(none new)* | Linear scaling and lever-balance torques. | **in:** `'2 maps to 6. 5 maps to ?'` → **`'15'`** |
| `13.00` | `ssat quantitative` | *(none new)* | Percentages, GCD, multi-step arithmetic. | **in:** `'25 percent of 80 ?'` → **`'20'`** |
| `14.00` | `ssat algebra` | *(none new)* | Linear equation solving (`ax + b = c`). | **in:** `'solve 3x + 2 = 14'` → **`'4'`** |
| `14.50` | `kindness and reciprocity` | *(none new)* | Prosocial/ethical dilemma choices (balanced prompt phrasings to block positional bias). | **in:** `'A friend is hurt. Comfort or ignore ?'` → **`'comfort'`** |
| `16.00` | `sat algebra` | *(none new)* | 2×2 linear systems and function evaluation. | **in:** `'x+y=7, x-y=3. find x'` → **`'5'`** |
| `17.00` | `sat data and probability` | *(none new)* | Discrete probability and exponential growth. | **in:** `'3 red, 1 blue. P(red) ?'` → **`'3/4'`** |
| `18.00` | `sat advanced math` | *(none new)* | Quadratic roots and Pythagorean geometry. | **in:** `'x^2 - 5x + 6 = 0. larger root ?'` → **`'3'`** |
| `20.00` | `gre quantitative comparison` | *(none new)* | Symbolic/numeric quantity comparison including `"cannot"`. | **in:** `'A: 3^2. B: 2^3. Compare ?'` → **`'A'`** |
| `21.00` | `gre combinatorics and probability` | *(none new)* | Combinations `C(n, k)` and inclusion–exclusion. | **in:** `'C(5, 2) ?'` → **`'10'`** |
| `22.00` | `gre college math` | *(none new)* | Introductory derivatives and 2×2 determinants. | **in:** `"f(t)=2t^2. find f'(3)"` → **`'12'`** |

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
