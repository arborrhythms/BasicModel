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

[Proposal for two biological clocks and normalized valuation](#normalized-valuation)
explains how to replace the present operator costs. It is pending review.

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
   game's policy. Distinct casts alone cannot prevent a change in operator
   choice when the menu expands.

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
   - **Static, balanced trials.** Generate foils, rehearsal order and signed outcomes
     before training. Exam predictions never select or reweight examples.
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

### Static practice and certification

Each chart game below age two begins with a fixed spoken cue. Treat the
phrase as one sign. For example, `Same word?` precedes both `Aster → Aster`
and `Aster → Asterx`. It carries no reward or answer.
Visual games include the same start mark `[[0,0,0,32]]` on every trial
to keep image processing active. This separate
sentence preserves the original sign and the distance from stimulus to probe.
In the examples below, context indices start after the opening cue.

The school builds each lesson once. At batch size 48, the activation lesson
has 48 trials and 238 sentences per pass. Its five delay groups have 10, 10,
9, 10 and 9 trials. The next lesson adds 24 matched and 24 mismatched
conversations. In the first 12 pairs, a rewarded intermediate translation
adds 24 turns. Each pass has 16 targets per spoken sign and 24 silent targets.
Two passes through the combined rehearsal file give **192 trials and 812
sentences**, including 96 activation trials.
These counts cover training passes. The stationary answer replay and the
held-out examinations are separate.

Each lane receives contiguous conversations. Rotate the starting game after
every six groups of examples so both games occur first and last in 24 lanes
each. Keep both members of a cue pair in the same order relative to the
other game. Test with new locations and neutral valence. Recheck every
earlier exam on the same reloaded checkpoint and inspect its operator trace.

For `s1_store_recall` and `s1_implies`, the first training third gives the
initial cue +0.5, the next gives the probe +0.5, and the final third removes
both. This is a scheduled stimulus, independent of the student's response.
The school sets `surpriseRememberThreshold=0.0`. Enabling `store` at
0.78 allocates the memory buffer. From then on, positive surprise after
the first round can trigger a write, subject to eligibility and capacity.
The chooser can still select `store`. The automatic recipe requires
`recall` and exact answers. A recipe without the zero threshold also
requires explicit `store`. A CSV selection alone cannot verify a write.

#### When to stop teaching

By default, `make age_gate` gives each stage at least two training passes.
After each pass the teacher rehearses the answers, saves a candidate, then
scores the whole mixed training file with the targets hidden. Each wrong
answer, including an incorrect silence or an intermediate response, counts
once. The teacher keeps the earliest checkpoint with the fewest errors.
It stops at zero errors, two consecutive passes without a new best, or
12 passes. Only then does it open the held-out exams and check retention.
A training plateau confers no age credit.

Set `AGE_GATE_EPOCHS` for the minimum, and use `--patience` and
`--max-passes` in `AGE_GATE_ARGS` for the waiting period and limit.
Use `--patience 0` for fixed budgets. Direct calls to `Teacher.school`
use fixed budgets unless given positive patience. The report records
`training_errors`, `training_targets`, `selected_pass`, `stop_reason`,
and all training trials and sentences including passes after the best one.

#### Selected regression checks

Run selected games in a separate output directory, for example

```sh
PYTHONPATH=bin .venv/bin/python bin/Teacher.py --school --probe-later \
  --stage s1_activate --stage 'recognise a form' --stage s1_store_recall \
  --epochs 2 --output output/selected-school
```

This trains the selected sequence and rechecks every preceding selected
game at each step. The command exits unsuccessfully on any failed exam
or retention check. Reuse the same corpus to compare revisions.
A later pass after a gap appears in the report and keeps its own checkpoint.
Only an advance through consecutive chart ages can replace the certified
checkpoint. The age gate separately compares achieved age to `--min-age`
when specified.

#### Graph control and stimulus cost

In school the ascent, summit and descent provide the execution context.
The grammar cannot select `conceptualize`, `visualize`, `imagine` or
`cognize`. Their historical milestones remain behavioral exams. From 0.54
through 0.75 the menu is `look done act activate`. The school sets
`softOpenOperators=0` so training also excludes every future action until
its scheduled age. A trace containing a graph execution fails qualification.
The school requires exact answers, sensory intake and all earlier exams.
A checkpoint produced under a different menu policy starts a fresh run.

The live UCS input supplies pleasure and pain on each round of the turn.
The direct cost adjustment is −valence once on the opening round, regardless
of the selected action or answer. At +0.5, the base round cost of 1/16
becomes −0.4375 before other terms. A later recall can carry part of that
cost forward. The critic estimates future cost separately for each choice.

On ArborStudio, a frozen activation checkpoint trained with zero external
valence (96 trials, 380 sentences) answered 48/48. Adding only
`conceptualize` to the exam menu gave 16/48, all for `self`. All 867
activations switched to conceptualizations at the same lane and step.
The other 882 actions stayed the same. No further teaching was involved.
The earlier training menu allowed soft opening, so this comparison cannot
isolate intrinsic credit or prior exploration.

#### Two time scales and the 0.75 foil check

The game name `cognize` denotes delayed naming at 0.70. The grammar
operation of the same name stays closed. A percept delay advances once per
new input in a conversation. A decision delay advances once per active
internal round. For A followed by B, the external predecessor throughout B
is A. The internal predecessor changes as the model thinks. The present
0.82 lesson shows A and B together. Testing a temporal association would
require presenting A and B separately and probing A without B visible.

The UCS seats carry pleasure and pain into ascent. Each pole takes the
maximum of the external value and incoming recalled pole. The opening
charge uses the external poles alone. The first successful recall of a
given memory per lane transfers half its signed trace, weighted by 0.9
in decision cost. A later round can also earn intrinsic relief when
prediction errors fall. The delayed sensory association learns from
successive inputs separately from this decision credit.

The 0.75 checkpoint received 24 spoken and 24 silent training labels.
All 24 foils had known silence labels. On a four-byte output canvas with
silence expected, the answer charge was 0 for silence, 3.20 for `Ash`
and 4.12 for `Ashx`. With `Ash` expected, emitting `Ashx` cost only
0.075. These are diagnostic answer charges for constructed outputs.
All 48 training probes and eight held-out probes returned `Beryl` despite
differences in the hidden features of each matched and suffixed pair.

#### ArborStudio results through 1.00 with game cues, 2027-01-01

**Certified age 0.54.** This sweep predates automatic storage. Rechecking
the frozen 0.78 checkpoint with automatic storage enabled still gave
16/48, always `orb`, with 2,864 recall selections. This did not test
learning under automatic storage. The diagnostic sweep used MPS, bf16, MLX native,
48 lanes and one fixed pass per stage. The cumulative run in
`basicmodel-school-marked/output/school-codex-curriculum` trained on
240 trials and 892 sentences at 0.70, then ran out of long-term relation
capacity during stationary answer rehearsal. There is no cumulative score
at 0.70 or beyond. Each later row comes from a separate fresh student
using the same corpus in `output/selected-<stage>`. An isolated pass
provides a regression check for that game alone.

| Age and game | Training trials / sentences | Exact | Collapsed flag | Correct by class and observed output | Exam operators |
| --- | ---: | ---: | --- | --- | --- |
| 0.54 Activate | 48 / 238 | 48/48 | No | Felix, cat and self each 16/16 | activate, done, look |
| 0.58 Match | 96 / 406 | 16/48 | Yes | Ciao and mat each 8/8, dog 0/8, silence 0/24. Returned Ciao 32 times and mat 16 times. | activate, done, look |
| 0.62 Visualize | 144 / 550 | 0/48 | Yes | bell, flash and rug each 0/16. Always returned `Ciaof`. | activate, look |
| 0.66 Imagine | 192 / 742 | 0/48 | Yes | glow, shade, stripe and silence all 0%. Always returned `self` one position late. | activate, done, look |
| 0.70 Cognize | 48 / 144 | 2/8 | Yes | Beryl 2/2, Aster, Linden and Sorrel each 0/2. Always returned Beryl. | activate, look |
| 0.75 Recognise a form | 48 / 144 | 1/8 | Yes | Beryl 1/1, the other three names 0/1 each, silence 0/4. Always returned Beryl. | activate, look |
| 0.78 Store and recall | 48 / 478 | 16/48 | Yes | orb 16/16, arc and dot each 0/16. Always returned orb. | done, look, recall |
| 0.82 Sign | 48 / 144 | 0/48 | No | ring and wave each 0/24. Silent 48 times. | activate, look |
| 0.86 Implies | 48 / 192 | 23/48 | No | pip 13/16, rim 10/16, hub 0/16. Returned pip 27 times and rim 21 times. | activate, look |
| 0.90 Act | 48 / 144 | 48/48 | No | hum, nod and tap each 16/16 | activate, done, look |
| 0.94 Noun | 48 / 192 | 48/48 | No | cup, key and pen each 16/16 | done, look, noun |
| 0.98 Nothing | 48 / 144 | 0/48 | No | true and false each 0/24. Silent 48 times despite 960 uses of `nothing`. | done, look, nothing |
| 1.00 Echo | 48 / 96 | 0/19 | Yes | All 19 signs 0/1. Always returned `S`. | look, noun |

Earlier exams in age order scored **16/48** after 0.58, **16/48 and 0/48**
after 0.62, and **16/48, 8/48 and 0/48** after 0.66. At 0.58 the activation
exam still recorded 1,203 activations. Only Felix remained correct.
The collapse flag requires the largest response share to exceed two
divided by the number of expected classes. With two classes even 100%
silence leaves the flag false. Check response counts on both binary games.

The training logs recorded 472 uses of `store`, 113 of `sign` and 203 of
`implies` in their respective games. Each had zero uses on its own exam.
The separate 0.75 plateau experiment used 192 trials and 576 sentences.
Training errors were 48, 46, 48 and 48 out of 48. Pass two scored 2/8
on the exam, both correct answers silent. No pair changed response when
the suffix was added.

For the 0.82 temperature comparison, both students started from the same
saved weights and saw the same 144 trials and 432 sentences. Each pass
reloaded the preceding checkpoint with the existing XML
`composeTemperature` setting for that pass. The 4 → 1 → 0 schedule
selected `sign` 127, 148 and 0 times. The constant 2 schedule selected it
127, 148 and 135 times. The first two pairs of training traces matched
byte for byte. Both greedy exams selected `activate` 768 times, never
selected `sign`, returned `kite ring` on all 48 probes and scored 0/48.
This comparison gives no reason to change the default temperature.

#### Earlier ArborStudio qualification with selectable graph operations, 2027-01-01

Before the spoken cues, with MPS, bf16, MLX native execution and 48 lanes, the school certified
**0.54**. The next checkpoint failed both the new task and retention.
The counts below come from `output/school-codex-curriculum/default/report.json`
in the `basicmodel-school-step` checkout. The retention row reuses the second
checkpoint without further training.

| Exam | Training trials / sentences | Exact | Accuracy by expected sign | Most frequent output | Collapsed | Operators exercised |
| --- | ---: | ---: | --- | ---: | --- | --- |
| Activate | 96 / 380 | 48/48 | Felix, self, cat each 100% | 33.3% | No | look, activate, done |
| Conceptualize | 192 / 620 | 0/48 | Ciao, dog, mat, silence each 0% | 33.3% | No | look, conceptualize, done |
| Activate again | 0 / 0 | 0/48 | Felix, self, cat each 0% | 66.7% | No | look, conceptualize, done |

Every dog probe produced `Cdog` and every Ciao probe produced `Ciaoiaoo`
whether the cue matched or differed. No foil produced silence. The retention
trace replaced 867 activations with 867 conceptualizations. A varied output
distribution alone therefore gives no evidence of mastery.

On the earlier full-strength foil checkpoint, the `self` prefix persisted
on all 48 probes when foil valence was removed and again when both valences
were removed. This isolates the effect of valence at presentation time.
It does not determine how the earlier rewards influenced training.

The other static schedules below used fresh spatial samples. They compare
whole curricula, so differences between runs cannot establish the effect
of one variable in isolation. Training counts are trials / sentences.
All completed retention exams after opening conceptualization recorded
zero uses of `activate`.

| Practice schedule | Activation training | Activation score | Mixed training | Conceptualize score | Conceptualize collapsed | Activation retained |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| Paired probes, ±0.25 fading halfway, original order | 96 / 380 | 48/48 | 192 / 572 | 0/48 | Yes | 32/48 |
| Paired probes, rotated order | 96 / 380 | 48/48 | 192 / 572 | 0/48 | Yes | 0/48 |
| Reward and require silence on opening cues, fade reward halfway | 96 / 380 | 48/48 | 192 / 572 | 0/48 | Yes | 16/48 |
| Reward activation cues and probes | 96 / 380 | 32/48 | — | — | — | — |
| Two activation trials per conceptualization trial | 96 / 380 | 48/48 | 288 / 952 | 0/48 | Yes | 0/48 |
| Intermediate translation, single pass | 48 / 190 | 48/48 | 96 / 310 | 0/48 | No | 0/48 |

### 2.1 Animus Conditioning Battery (No Age Gate, `0.00–0.50`)

| Age | Stage / Game | Operator(s) | Test & Game Format (Anti-Cheat / Isolation) | Example Trial (Input → Output) |
| :--- | :--- | :--- | :--- | :--- |
| `0.00` | `AnimusConditioning` (`habituation`, `sensitization`) | `look`, `act`, `done` | Single-order battery across disjoint `intensity` and `text` modalities; repeated/intense stimuli. | **Habituation:** `text='bell'` × N → response decreases<br>**Sensitization:** `scene=[px@250]` → `text='bell'` → response increases |
| `0.00` | Classical (`acquisition`, `extinction`, `generalization`, `discrimination`, `second-order`, `blocking`, `overshadowing`, `inhibition`, `patterning`) | `look`, `act`, `done` | CS/US pairing with held-out shifted forms (capitalized word / +1 col, +1 level intensity). | **Acquisition:** `text='bell'` → `scene=[px@250]` (US)<br>**Probe:** `text='Bell'` (shifted CS) → conditioned response<br>**2nd-order:** `text='lamp'` → US; `text='bell'` → `text='lamp'`; probe `text='bell'` → CR |
| `0.00` | Operant (`positive`, `omission`, `shaping`, `control`, `chain`, `operant-extinction`, `FR-1`, `FR-k`, `FI-k`, `VR`, `VI`) & Arenas (`approach`, `beacon`, `switch`, `steps`) | `look`, `act`, `done` | Spatial lever/pellet strokes; varied target locations to block fixed-direction cheats. | **Operant:** `text='bell', scene=[lever]` → motor stroke (`act`) → reward (`cost < 0`)<br>**Arena:** `scene={agent:(x,y)@255, pellet:(px,py)@170}` → step strokes → `agent == pellet` (`cost < 0`) |

### 2.2 System 1 — Pre-Consolidation (`0.54–0.98`, Sleep Consolidation OFF)

| Age | Stage / Game | Operator(s) Introduced | Test & Game Format (Anti-Cheat / Stimulus Isolation) | Example Trial (Input → Output) |
| :--- | :--- | :--- | :--- | :--- |
| `0.54` | `s1_activate` | `activate` | Disjoint spatial halves (`x ∈ [0,15]` train, `[16,31]` test), delay `0–4` distractors, cast `Felix`/`self`/`cat`. | **Game** `Keep`<br>**ctx[0]:** `text='Felix', scene=[[2,7,0,224],[3,7,0,224]]`<br>**in:** `text='', scene=[[2,7,0,224],[3,7,0,224]]` → **`'Felix'`** |
| `0.58` | `s1_conceptualize` | *(none new)* | Pair each sign with a translated match and a translated foil from the other two forms. Reverse pair direction every six trials. In the first half of training, name a horizontal translation at +0.5 before the neutral diagonal probe. Omit this step in the second half and on the exam. | **Game** `Match`<br>**Cue** `Ciao` at `[[3,10,0,192],[3,11,0,192]]`<br>**Training step** `[[4,10,0,192],[4,11,0,192]]` → `Ciao`<br>**Match** `[[4,11,0,192],[4,12,0,192]]` → `Ciao`<br>**Foil** `[[4,11,0,128],[5,11,0,128],[5,12,0,128]]` → `''` |
| `0.62` | `s1_visualize` | *(none new)* | Cross-modal sign → sensory recall game, disjoint cast `rug`/`bell`/`flash`. | **Game** `Picture it`<br>**ctx[0]:** `text='rug', scene=[[0,26,0,96],[0,27,0,96],[0,28,0,96]]`<br>**in:** `text='rug'` → **`'rug'`** |
| `0.66` | `s1_imagine` | *(none new)* | Absent-region query: Turn 0 whole region (`p\|q` or `p`), Turn 1 cue `p`, Probe `q` → sign iff `q ∈ whole`. Disjoint cast `glow`/`stripe`/`shade`. | **Game** `In there?`<br>**ctx[0]:** `text='glow', scene=[[11,15,0,255]]`<br>**ctx[1]:** `text='', scene=[[11,15,0,255]]`<br>**in:** `text='', scene=[[12,15,0,255]]` → **`''`** |
| `0.70` | `cognize` | *(none new)* | Object permanence: unseen reserved cast (`Aster` vs `Ash` train) with non-grammatical cue signs `["?", "!"]`. | **Game** `Say again`<br>**ctx[0]:** `'Aster'`<br>**in:** `'?'` → **`'Aster'`** *(also `'!'` → `'Aster'`)* |
| `0.75` | `recognise a form` | *(none new)* | Same/different form discrimination with near-match suffix distractors on reserved cast. | **Game** `Same word?`<br>**ctx[0]:** `'Aster'`<br>**in:** `'Aster'` → **`'Aster'`**<br>**ctx[0]:** `'Aster'`; **in:** `'Asterx'` → **`''`** |
| `0.78` | `s1_store_recall` | `recall`, plus `store` in compatibility modes | Turn 0 shows cue+sign, `5–9` distractor turns (test `8–9`), final turn is neutral `anchor` (`x, 4`), disjoint cast `orb`/`arc`/`dot`. | **Game** `Remember later`<br>**ctx[0]:** `text='orb', scene=[[0,26,0,232],[1,26,0,232],[2,27,0,232]]`<br>**ctx[1–5]:** 5 alternating grain/beam distractor scenes (`text=''`)<br>**in:** `text='', scene=[[0,4,0,255]]` → **`'orb'`** |
| `0.82` | `s1_sign` | `sign` | Sign pairing with translated probe, `kite→ring` and `leaf→wave`. | **Game** `Which partner?`<br>**Cue** `kite ring` with kite at (3, 10)<br>**Probe** `kite` with kite at (4, 11) → `ring` |
| `0.86` | `s1_implies` | `implies` | Forward behavioral chain: `(A, scene A)` → `(B, scene B)` → probe `(A, scene A)` expects `B`. Permuted `(A, B)` pairs on `pip`/`rim`/`hub` so static `A → B` fails. | **Game** `What's next?`<br>**ctx[0]:** `text='pip', scene=[[9,7,0,136],[9,9,0,136]]`<br>**ctx[1]:** `text='rim', scene=[[10,9,0,104],[10,11,0,104],[11,9,0,104]]`<br>**in:** `text='pip', scene=[[9,7,0,136],[9,9,0,136]]` → **`'rim'`** |
| `0.90` | `s1_act` | `act` | Voluntary motor emission game producing target motor stroke on `tap`/`nod`/`hum`. | **Game** `Do this`<br>**ctx[0]:** `text='tap', scene=[[8,18,0,248],[9,19,0,248]]`<br>**in:** `text='', scene=[[8,18,0,248],[9,19,0,248]]` → **`'tap'`** |
| `0.94` | `s1_noun` | `noun` | Isolate a named entity among all ordered pairs of `cup`, `key` and `pen`. | **Game** `Name it`<br>**Cue** `cup` with cup at (0, 7)<br>**Distractor** `key` with key at (1, 9)<br>**Probe** cup alone at (0, 7) → `cup` |
| `0.98` | `s1_nothing` | `nothing` | Empty-field vs single-pixel presence discrimination (`anchor` + field → `'true'`/`'false'`). | **Game** `Anything there?`<br>**ctx[0]:** `text='', scene=[[9,4,0,255]]`<br>**in:** `text='', scene=[]` → **`'false'`** |

### 2.3 System 1 — Post-Consolidation (`1.00–1.46`, Sleep Consolidation ON)

Spatial field games place the anchor four rows above the sampled origin.
This keeps empty observations distinct after XML deduplication. Training
alternates outcomes for `everything`, `union`, `underlap` and `conjunction`
while the exam preserves the full original combination cycle. At 48 trials
each binary field lesson has 24 true and 24 false training answers.

*At age `1.0`, offline sleep consolidation in [`Sleep.py`](../bin/Sleep.py) activates (`CONSOLIDATION_MIN_AGE = 1.0`). Text tokens still serve as fixed signs until age `2.0`.*

| Age | Stage / Game | Operator(s) Introduced | Test & Game Format (Anti-Cheat / Stimulus Isolation) | Example Trial (Input → Output) |
| :--- | :--- | :--- | :--- | :--- |
| `1.00` | `test_echo_a_word_with_its_own_look` | *(consolidation milestone)* | Full lesson-word vocabulary echo (single-word reproduction under slot alignment). | **Game** `Say`<br>**in:** `'This is that'` *(place 0)* → **`'This'`** |
| `1.02` | `s1_everything` | `everything` | Full 32×32 field vs empty vs single-pixel discrimination. | **Game** `All filled?`<br>**ctx[0]:** `text='', scene=[[13,4,0,255]]`<br>**in:** `text='everything', scene=1024px (full 32×32)` → **`'true'`** |
| `1.06` | `not` | `not` | Whole-field presence/absence complement (`not true`→`false`, `not false`→`true`, backed by 32×32 field flips). | **Game** `Opposite`<br>**ctx[0]:** `text='field', scene=[[10,4,0,255]]`<br>**ctx[1]:** `text='true', scene=[[10,12,0,255]]`<br>**in:** `'not true'` → **`'false'`** |
| `1.10` | `s1_measure` | `measure` | Time-local measurement superseding a conflicting earlier observation. | **Game** `What now?`<br>**ctx[0]:** `text='', scene=[[3,4,0,255]]`<br>**ctx[1]:** `text='', scene=[[3,8,0,255]]`<br>**in:** `text='', scene=[]` → **`'false'`** |
| `1.14` | `s1_intersection` | `intersection` | Two-turn spatial fields `(p,p)`, `(p,q)`, `(∅,q)`, `(p∪q,p)` → nonempty overlap sign. | **Game** `Common spots?`<br>**ctx[0]:** `anchor [[14,15,0,255]]`<br>**ctx[1]:** `[[2,19,0,255]]`; **ctx[2]:** `[[2,19,0,255]]`<br>**in:** `'intersection'` → **`'true'`** |
| `1.18` | `s1_union` | `union` | Two-turn spatial fields `(∅,∅)`, `(p,∅)`, `(∅,q)`, `(p,q)` → nonempty union sign. | **Game** `Either one?`<br>**ctx[0]:** `anchor [[4,4,0,255]]`<br>**ctx[1]:** `[]`; **ctx[2]:** `[]`<br>**in:** `'union'` → **`'false'`** |
| `1.22` | `s1_complement` | `complement` | Two-turn spatial set difference `left - right` nonemptiness. | **Game** `What's left?`<br>**ctx[0]:** `anchor [[5,12,0,255]]`<br>**ctx[1]:** `[[5,16,0,255]]`; **ctx[2]:** `[[5,16,0,255]]`<br>**in:** `'complement'` → **`'false'`** |
| `1.26` | `s1_overlap` | `overlap` | Shared spatial support check over randomized held-out patches. | **Game** `Any overlap?`<br>**ctx[0]:** `anchor [[15,2,0,255]]`<br>**ctx[1]:** `[[3,6,0,255]]`; **ctx[2]:** `[[3,6,0,255]]`<br>**in:** `'overlap'` → **`'true'`** |
| `1.30` | `s1_underlap` | `underlap` | Symmetric difference / disjoint support check over randomized patches. | **Game** `Any difference?`<br>**ctx[0]:** `anchor [[1,22,0,255]]`<br>**ctx[1]:** `[[1,26,0,255]]`; **ctx[2]:** `[[1,26,0,255]]`<br>**in:** `'underlap'` → **`'false'`** |
| `1.34` | `s1_connected` | `connected` | 4-neighbor adjacency (`\|Δx\|+\|Δy\|==1` vs `2`) at held-out locations. | **Game** `Touching?`<br>**ctx[0]:** `anchor [[14,4,0,255]]`<br>**ctx[1]:** `[[2,8,0,255]]`; **ctx[2]:** `[[4,8,0,255]]`<br>**in:** `'connected'` → **`'false'`** |
| `1.38` | `s1_boundary` | `boundary` | 3×3 region edge vs interior pixel classification at held-out coordinates. | **Game** `On edge?`<br>**ctx[0]:** `anchor [[4,8,0,255]]`<br>**ctx[1]:** `9px 3×3 [[4,12]…[6,14]]`<br>**in:** `text='boundary', scene=[[5,13,0,255]]` → **`'false'`** |
| `1.42` | `s1_conjunction` | `conjunction` | Two-turn presence conjunction across all 4 truth combinations. | **Game** `Both there?`<br>**ctx[0]:** `anchor [[1,4,0,255]]`<br>**ctx[1]:** `[]`; **ctx[2]:** `[]`<br>**in:** `'false and false'` → **`'false'`** |
| `1.46` | `and and or` | `disjunction` *(+ `conjunction`)* | All 8 Boolean pairs (`false/true × and/or × false/true`) grounded in two sensory turns. | **Game** `Check these`<br>**ctx[0]:** `anchor [[9,4,0,255]]`<br>**ctx[1]:** `[]`; **ctx[2]:** `[]`<br>**in:** `'false and false'` → **`'false'`** |

### 2.4 Symbolic Grounding Transition (`1.50–1.95`)

*Target operators from [`operator-ages.json`](../data/lessons/operator-ages.json) that currently need dedicated single-operator game gates in `age-chart.json` before full System 2 comprehension at `2.0`.*

| Age | Stage / Game | Operator(s) Introduced | Test & Game Format (Anti-Cheat / Stimulus Isolation) | Example Trial (Input → Output) |
| :--- | :--- | :--- | :--- | :--- |
| `1.50` | `Felix` *(+ `interpret`)* | `interpret` | First-ten vocabulary echo; word → grounded concept mapping. | **Game** `Say this`<br>**in:** `'Felix'` → **`'Felix'`** |
| `1.55` *(proposed)* | *(new gate)* | `symbolize` | Grounded sensory concept → word symbol naming on disjoint shapes. | *(proposed)* **in:** `scene=[shape]` → **`'word'`** |
| `1.65` *(proposed)* | *(new gate)* | `define` | Reciprocal novel word–concept definition tested in both directions. | *(proposed)* **ctx:** `'glorp = [shape]'`<br>**in:** `[shape]` → **`'glorp'`**; **in:** `'glorp'` → **`[shape]`** |
| `1.70` | `twenty words` | *(none new)* | Full lesson-word vocabulary + `cat` retention check. | **Game** `Repeat`<br>**in:** `'cat'` → **`'cat'`** |
| `1.75` | `test_echo_a_sentence_of_two_words` | *(none new)* | Two-word sequence echo preserving order. | **Game** `Repeat both`<br>**in:** `'This is.'` → **`'This is.'`** |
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

---

<a id="normalized-valuation"></a>
## 4. Proposal for two biological clocks and normalized valuation

**Status — experimental.** Sections 4.1–4.7 describe the design and
acceptance criteria. Section 4.8 describes the opt-in implementation and
its limits.

**Objective.** Give the animal two sources of value. The world
supplies pleasure and pain through the unconditioned stimulus (UCS).
Thinking supplies information gain or loss (IT). Standardize each against
the animal's own history, then give each half the weight in an encounter.
Keep physical limits on work and memory. Remove the separate rewards and
prices attached to named operations.

The two questions are *How did this encounter feel compared with what is
usual?* and *How much did thinking improve my prediction compared with what
is usual?* One can be favorable while the other is adverse. Preserve both
answers through credit assignment.

### 4.1 Two biological clocks

Each lane stores an episode identity and two integer counters, world step
$w$ and thought step $k$. Display them as `w.k`. The dot separates integers.
**1.10 follows 1.9 and precedes 2.0.** Never use decimal arithmetic or
lexical sorting on these labels. Reserve `w.0` for intake before any choice.

| Time | Event | Current input | Input delayed by one world step | Previous internal state |
| --- | --- | --- | --- | --- |
| 1.0 | Admit A and latch its bodily evidence | A | None | Opening state |
| 1.1 | Activate | A | None | State at 1.0 |
| 1.2 | Compare A with the forecast. Automatically record A if eligible. | A | None | State at 1.1 |
| 1.3 | Predict the next sign | A | None | State at 1.2 |
| 1.4 | Finish the response | A | None | State at 1.3 |
| 2.0 | Admit B and resolve the forecast of B | B | A | New opening state |
| 2.1 | Recall | B | A | State at 2.0 |
| 2.2 | Revise the next forecast | B | A | State at 2.1 |
| 3.0 | Admit the next A | A | B | New opening state |

- **World clock.** Advance once when a new observation is accepted, even
  if identical to its predecessor. A school turn, including a spoken game
  cue, is one observation. Text and a scene arriving together share a tick.
  A bodily consequence delivered with that observation belongs to that tick.
  A separately delivered environmental outcome gets its own tick.
- **Internal clock.** Advance once per active ascent–summit–descent round.
  Concurrent operations using the same entering state share a step.
  An attempted operation can consume a step even if it fails. Padding,
  inactive lanes and bookkeeping consume none. Finishing a thought does
  not advance the world.
- **Rollover.** Freeze the departing forecast and its credit record before
  admitting new evidence. Shift the percept delay exactly once and reset
  $k$ to zero. Retain the preceding encounter's last decision separately
  for delayed consequences. No fictitious internal edge crosses intake.
  At a conversation boundary clear both delays and unresolved links.
  Mark unobserved outcomes as missing. Preserve long-term memory and the
  animal's running statistics.
- **Presentation independence.** A packed brick may contain several world
  steps, or a step may span bricks. Neither a brick boundary nor a batch
  index is a biological tick. Sleep and stationary replay reuse event
  identities and cannot create new live UCS observations.

The existing [percept delay](../bin/Articulation.py) and
[adjacent decision credit](../bin/ViterbiCredit.py) provide starting points.
A one-step delay here means the previous sample on the specified clock.
The temporal-difference eligibility parameter $\lambda$ is a separate choice.

For a temporal sign lesson, show A, then B, then probe A for B. Include
intervening unrelated signs and vary the most recent partner so copying
the last input cannot solve the game. This is a proposed test. The present
0.82 lesson introduces A and B together.

#### Automatic storage and voluntary recall at 0.78

**Proposed policy.** Let the animal remember an eligible experience
automatically. Let it learn when to call `recall()` and how to use what
returns. This removes one prerequisite choice from the delayed task.
The earlier frozen checkpoint already called `recall()` 2,864 times while
answering only 16/48 correctly. The question is whether automatic storage
makes the *right episode* available when needed.

**Current behavior.** The school sets `surpriseRememberThreshold=0.0`.
[Surprise detection](../bin/SensoryField.py) can request a write on positive
surprise after the opening round. A zero threshold does not guarantee a
write. [SentenceAttends](../bin/SentenceAttends.py) currently allocates the
record buffer only when `store` is enabled in the operator menu. Simply
removing the command would disable the mechanism we need.

**Proposed transition rules**

1. At 0.78 enable episodic recording independently of grammar availability.
   Keep it enabled in subsequent school stages. In automatic mode omit
   `store` from voluntary choices in both training and assessment. Leave
   `recall` available. Preserve explicit storage for other configurations
   and for the comparison experiment.
2. At each world intake open one pending record per active lane, identified
   by episode and world step. On the first eligible internal round after
   opening, snapshot the observed content and original bodily poles.
   Require positive surprise at the school threshold, a storable observation,
   an atomic percept or admissible closed root, and available capacity.
   Use only evidence available to the animal. Never read the answer,
   stage-specific labels, future inputs or the cue's position to decide
   what to keep.
3. Commit at most one successful automatic record per lane and world step.
   A write accompanies an existing thought. It consumes storage but no
   extra tick or action. Repeated ascent, a simultaneous explicit request
   in compatibility mode, and retries cannot duplicate a committed record.
   Apply the same rule to cues and distractors. At rollover close an
   uncommitted request with its reason. Never carry it into the next input.
4. Retrieval reads previously committed records. A record created this
   world step becomes eligible for retrieval at the next world step.
   Never count a write as a recall hit. Keep the existing memory limits,
   residency checks and episode isolation. During an exam, allow the
   within-trial memory needed for recall without teaching on test answers
   or carrying one test conversation's new records into the next.
5. Record the write's origin separately from the voluntary action.
   An automatic write creates no `store` selection, critic target, birth
   rebate, fresh UCS or IT benefit. Never charge the coincident operator
   for the write. Score a subsequent recall by its change in the forecast
   under sections 4.2–4.4. Preserve the stored experience for association.
6. Log write attempts, commits, rejection reasons, evictions, retrieval
   attempts, hits and source event identifiers separately from the
   operator CSV. Include per-lane timestamps so an assessor can distinguish
   failure to encode, loss during distraction, retrieval of a different
   record, and failure to answer after a correct retrieval.

**Acceptance.** Test a fresh cue followed by distractors and a neutral
probe, in serial and packed execution. Demonstrate a committed automatic
record and a later hit on that record with zero voluntary `store` calls.
Test repeated thoughts, repeated inputs on distinct world steps, zero
surprise, saturated capacity, lane resets and replay. Include a negative
control with recording disabled and no pre-existing cue memory. Compare
fresh training under explicit-only, current surprise-assisted and automatic
policies with identical static lessons and budgets. Report cue survival
and correct-source hits separately from the answer score. Qualification
still requires the correct menu, sensory intake, exercised `recall`, exact
answers and full retention. An automatic write cannot satisfy the recall
requirement. Keep the explicit-mode `store` evidence check.

### 4.2 Define the two observations before combining them

Use **positive cost for adverse outcomes** and **negative cost for benefit**.
Keep raw observations, predictions and resulting errors separately.

#### External cost from the world

For a delivered valence $v_w$ clamped to $[-1,1]$, retain the existing
pleasure and pain inputs of [Proprioception](../bin/Proprioception.py).

$$
U_w = \mathrm{pain}_w - \mathrm{pleasure}_w
    = \max(-v_w,0)-\max(v_w,0).
$$

The external error is the deviation of $U_w$ from its preceding running
mean. This is the first proposed baseline. A stimulus-specific prediction
of pain or pleasure can still be learned. Subtracting that forecast again
would change the objective to unexpected affect and could make a perfectly
predicted injury appear harmless.

A live neutral observation is a measured zero. An absent UCS channel,
unjudged trial or padded row supplies no sample. Record an explicit validity
bit at intake. Preserve whether XML valence was supplied before any loader
fills missing values with zero. For an omission experiment mark the expected
outcome window as judged, even if no reward arrived.

The live poles can inform every ascent. Count the event once, at its
world timestamp. Assign a consequence to the preceding eligible action or
cue that predicted it. A first uncaused stimulus can teach association
without paying the first operator that happens to follow it. Recalled and
anticipated pleasure remain available to top-down activation. Neither
constitutes a fresh bodily event. Preserve absolute pain and pleasure for
safety and perception even when adaptation changes relative value.

#### Internal cost from information

At intake identify the outcome $y$ being forecast, the time it will be
observable and the evidence available before each decision. Record the
forecast $q_k$ after thought $k$, including a baseline $q_0$ before voluntary
action. Freeze the target definition, scoring rule and baseline throughout
the encounter. Score predictions only after the outcome is known.

$$
L_k(y)=-\log_2 q_k(y),\qquad
d_k=L_k-L_{k-1}=\log_2\frac{q_{k-1}(y)}{q_k(y)}.
$$

$$
I_w=\sum_{k=1}^{K_w} d_k=L_{K_w}-L_0.
$$

Here $I_w$ is a **signed change in description length**, in bits. It can be
negative. It measures realized predictive improvement against the same
outcome. It is neither the entropy of activation nor a reward for confidence
alone. Moving the correct outcome from probability 1/4 to 1/2 earns one bit
of benefit. Reversing that change costs one bit. Repeating an unchanged
forecast earns zero. The first and last predictions suffice for encounter
valuation. Intermediate predictions explain which operations helped.

| Scoring case | Observable outcome and probability model |
| --- | --- |
| Supervised answer | Probability of the requested response including its position, content and termination. Factor a sequence into conditional probabilities. Silence is an immediate end event. An absent target supplies no answer observation. |
| Same/different form | Score the probability of speaking versus silence, then the conditional content given speech. For an `Ashx` foil with 1% probability assigned to silence, the cost is 6.64 bits even if `Ash` is a good reconstruction. Count the two factors once as the joint answer. |
| Unsupervised expectation | Forecast the next external observation, or a specified withheld region of the current one. Save the prediction before observing the target. Never score copying a visible target as foresight. |
| Scene, intensity or continuous output | Use fixed quantization and normalized bin probabilities, or a calibrated conditional density with a common reference measure. For fixed Gaussian variance $s^2$, the change in bits is the change in squared residual divided by $2s^2\ln 2$. Include the normalization term if variance changes. |
| Memory or relation | Score the same future outcome before and after retrieval, binding or inference. With three equiprobable signs, increasing the correct sign from 1/3 to 0.95 earns $\log_2(2.85)=1.51$ bits. |

The first specification uses the answer when supervised, otherwise a
predeclared withheld or next-world target. A next-world score belongs to the
forecasting encounter even if resolved later. If several observations form
one outcome, use a declared joint code with conditional factors. Never sum
multiple readings of the same evidence. Record resolution and target size.
Exclude UCS itself from this first IT target to avoid scoring the same
bodily event twice.

Current activation, truth poles, pyramid overlap and critic scores do not
automatically define probabilities. Require an independently calibrated
readout, fitted on training data only, with a declared probability floor
and renormalization. Compare held-out log loss and reliability against a
frequency baseline. Freeze the readout across each before/after comparison.
Keep an unsupported measurement in its native units and report missing IT
until a valid code exists. No arbitrary logarithm of a residual is allowed.

### 4.3 Whiten each source over time

Use two independent running standardizers for each animal. All operators,
games and lanes share the same UCS history and the same IT history.
Whitening here means **marginal centering and scaling**. It leaves
correlation between the sources intact. It does not make their distributions
identical or turn pleasure into bits.

For $X\in\{U,I\}$ use the statistics available before the encounter.
Let $s_X=\sqrt{\max(V_X,\epsilon_X^2)}$ where $V_X$ is the running
variance and $\epsilon_X$ is a floor in that source's own units.

$$
z_X=\frac{X_w-\mu_X}{s_X},\qquad
Z_X=\operatorname{clip}(z_X,-b,b).
$$

Normalize **one IT total per encounter**. Centering each thought separately
would pay the historical mean once per thought and break the cancellation
of redundant loops. Keep round-level statistics for diagnosis only.

For the first experiment, use population moments over the previous $N$
valid observations per source. Declare $N$, a minimum history $n_{min}$,
both floors and the symmetric clip bound $b$ before collecting results.
Select them on a training-only calibration stream, record them with the
checkpoint and hold them fixed during comparisons. These are open
experimental settings. Unit variance is approximate when floors or clipping
are active.

1. Snapshot both histories at intake. Keep those snapshots with any delayed
   forecast. Never let an outcome set its own scale.
2. Until a source has $n_{min}$ observations with usable variation, record
   its raw values but emit zero standardized credit for that source.
   Never divide by a near-zero estimate to amplify a first outlier.
3. Settle each valid event once. Update the window with its raw value after
   scoring, even during warm-up. Simultaneous lanes use one snapshot.
   Append their observations in stable event order. Preserve unresolved
   forecasts across packing boundaries and exclude future samples from
   earlier snapshots.
4. Save histories, counters, pending event identities and snapshots for
   exact training resume. Freeze statistics during assessment, sleep and
   stationary replay. Log the count of missing, warming and clipped samples.

### 4.4 Combine cost and benefit, then distribute credit

Let $m_U,m_I$ indicate that a source is observed and ready. A missing
contribution is zero **after** standardization. Keep the denominator fixed
so losing a channel cannot double the other one's influence.

$$
B_w=\tfrac12\left(m_U[-Z_U]_+ + m_I[-Z_I]_+\right)
$$

$$
C_w=\tfrac12\left(m_U[Z_U]_+ + m_I[Z_I]_+\right)
$$

$$
J_w=C_w-B_w=\tfrac12(m_U Z_U+m_I Z_I),\qquad [x]_+=\max(x,0).
$$

Keep benefit in **For** and cost in **Against** on the valuation path.
Basic minimizes $J_w$. Preserve Erasmus's existing lane convention.
Truth, provenance and trust remain separate from valuation. Equal marginal
weight is a policy choice. Report the two contributions and their correlation
alongside the net value. Equal weight does not guarantee equal influence
when their availability, tails or correlations differ.

**Worked encounter.** Suppose a mildly painful outcome has $U=0.25$,
$\mu_U=0$ and $s_U=0.25$. It contributes $Z_U=+1$. Two thoughts improve
the probability of the correct response from 1/4 to 1/2 to 1. Their total
is $I=-2$ bits. With $\mu_I=-0.5$ bits and $s_I=0.75$ bits, $Z_I=-2$.
With both channels ready and no clipping, For receives 1, Against receives
0.5 and the net cost is **−0.5**. The pain remains observable. Inserting
a redundant thought changes none of these numbers.

**Credit conservation.** Keep a separate record of the outcome's value and
which decisions predicted it. For unclipped IT, assign $d_k/(2s_I)$ to
each eligible step and keep $-\mu_I/(2s_I)$ as one encounter baseline.
Under clipping, multiply both by $Z_I/z_I$ when $z_I\ne0$ and by 1
otherwise. Apply the readiness mask to both. The pieces sum to the IT
contribution. The baseline is independent of the operation and must never
reward a specific choice. An unchanged forecast has zero raw gain even when the encounter
baseline makes its standardized score nonzero.

Settle the external half once on the world transition that caused or
predicted the outcome. Use the existing temporal credit mechanism within a world step. At rollover, explicitly link
the saved preceding choice to its observed consequence. Never bootstrap
across an unrelated world step or conversation. An unassigned outcome
remains in the encounter record. Shared internal commands receive one joint
transition. If individual attribution is required, split its change using
shares that sum to one. An earlier voluntary decision, such as attending to a cue, may
receive delayed credit through that same transition. An automatic write
has no decision of its own to reward.
Never add the full encounter score again at `done`. Use undiscounted
differences within an encounter. Any later discount across world steps
must depend on elapsed world time, independent of thought count.

### 4.5 Disposition of existing costs

The table covers the decision paths and their associated local objectives.
Some paths are optional or belong to different execution modes.
[Objective ownership](../bin/ObjectiveOwnership.py) routes local learning
terms. [Sentence credit](../bin/SentenceCredit.py) records the reconstruction,
expectation and answer components. In the current four-cortex online path,
[LocalLearning.attention](../bin/LocalLearning.py) selects supervised output
loss when available and otherwise uses the sensory components. Adding all
registry entries together would misrepresent this path.

| Existing mechanism and source | Proposed treatment |
| --- | --- |
| Live UCS, opening charge and contingent motor reinforcement in [SentenceAttends](../bin/SentenceAttends.py), [AnimusConditioning](../bin/AnimusConditioning.py) and [LocalLearning](../bin/LocalLearning.py) | **External.** One signed $U$ per judged world outcome. The motor prediction error trains its predictor. A delivered reward and the next reading of the same bodily event share an identity. |
| UCS association, second-order conditioning and extinction in [LocalLearning](../bin/LocalLearning.py) | **Local prediction.** Learn the expected poles from delayed cues, including judged omissions. An anticipated outcome contributes no new $U$. Keep eligibility and transfer rates separate from valuation. |
| Stored affect, first-hit recall scale 0.5 and subsequent 0.9 multiplier in [EpisodicMemory](../bin/EpisodicMemory.py) and [SentenceAttends](../bin/SentenceAttends.py) | **Internal.** Retain remembered poles as evidence. Replace the direct 0.45 transfer with the retrieval's $d_k$. A fresh memory identifier alone earns nothing. Keep hit and residency flags for diagnostics. |
| Store birth, use rebate, signed trace settlement, temporary pools and delegated memory options in [IdentityCredit](../bin/IdentityCredit.py) and [TemporaryPools](../bin/TemporaryPools.py) | **Delayed attribution.** Remove fixed rebates, extra option fees and repeated payment of past UCS. Link later predictive benefit or harm to the originating write. A surprise threshold controls admission only. Bound storage by capacity. |
| Text, image, sensory and definition reconstruction, hidden parts and omissions in [SentenceField](../bin/SentenceField.py), [ImagePercepts](../bin/ImagePercepts.py) and [LookForecast](../bin/LookForecast.py) | **Internal or local.** Use the log score of the predeclared withheld evidence. Keep coverage, positional overlap, missing-byte and reconstruction residuals for their local learners. Do not pay again for every layer or visible pixel. |
| Intra- and inter-observation expectation, percept and concept spread, surprise and look forecasts in [ConceptSpread](../bin/ConceptSpread.py) and [LookForecast](../bin/LookForecast.py) | **Internal.** Compare forecasts against the next admitted observation. A look at previously hidden evidence earns its share of the same change. A second prediction of the same target is a revision, not a second outcome. |
| Intrinsic relief from reconstruction and luminosity changes, mental error, lagged look settlement and order pressure in [SentenceAttends](../bin/SentenceAttends.py) and [LocalLearning](../bin/LocalLearning.py) | **Internal.** Replace separate relief coefficients and mental surcharges with $d_k$. Keep luminosity and structural order as diagnostics. Preserve the link to the issuing look. Increased order alone neither costs nor earns information. |
| Supervised text, scene, number, motor stroke, silence, unpainted noise and output residuals in [Models](../bin/Models.py), [Articulation](../bin/Articulation.py) and [SentenceField](../bin/SentenceField.py) | **Internal.** Score the declared output event once, including end, blank, position and modality. Keep raw motor and answer errors for local correction. Missing speech on a required answer must receive a scored failure even at timeout. |
| Answer multiplier, immediate termination, failure to try and length pressure in [SentencePath](../bin/SentencePath.py) and [Language](../bin/Language.py) | **Internal plus limits.** Retire the MAX_N answer multiplier and the automatic charge for early `done`. Score the actual emitted response including termination. Correct silence is valid. Bound output length by capacity. |
| Bind, identity, reference, equality, reservation and forest costs in [BindingAnswers](../bin/BindingAnswers.py), [IdentityCredit](../bin/IdentityCredit.py), [MemoryLink](../bin/MemoryLink.py), [EqualityLearning](../bin/EqualityLearning.py) and [LocalLearning](../bin/LocalLearning.py) | **Internal or local.** A resolved identity or relation changes the probability of the eventual answer or observation. Share that change among contributors. Keep structural validity, pending reservations and local residuals separate. Remove fixed close rebates and option prices. |
| Per-round effort, parallel command surcharge, failed operations, missed recall, refused bind or store in [Language](../bin/Language.py), [WffRound](../bin/WffRound.py) and [SentenceAttends](../bin/SentenceAttends.py) | **Resource and feasibility.** Replace `operatorCost / attentionBudget`, extra per-command fees and the quarter-cost failure penalty with real limits and counters. Preserve legal menus, structural checks and failure signals. A failed attempt spends its round and may lose predictive value. |
| Working-memory depth over time, reduction cost, read and look allowances in [SentencePath](../bin/SentencePath.py) and [QueryWork](../bin/QueryWork.py) | **Resource.** Enforce capacity and record peak depth, occupancy over time, reads, writes, rounds and strokes. Prefer less work for otherwise equal predictions and affect. No conversion from bytes or ticks to pleasure is assumed. |
| Inverse-chain residual, compressed terminal, horizon scaling, critic regression and temporal backups in [ViterbiCredit](../bin/ViterbiCredit.py) | **Credit machinery.** Replace the old terminal scaling and additive inverse-chain charge on this path with the two standardized contributions. Retain local inverse fitting. Train the critic on conserved returns. Check numeric range before enabling any bounded critic. Avoid a second nonlinear compression of the result. |
| Chooser, compose, generate, grammar, part and auxiliary lessons, regularizers and solver losses in [ObjectiveOwnership](../bin/ObjectiveOwnership.py), [GrammarLessons](../bin/GrammarLessons.py), [AttentionLesson](../bin/AttentionLesson.py) and [SentenceTraining](../bin/SentenceTraining.py) | **Local learning.** Keep supervised corrections, numerical stabilization, sparsity and representation constraints with their current owners. Only a predeclared scored outcome enters IT. A training loss, replay pass or parameter update creates no additional reward. |

**Resource policy.** The first experiment retains fixed attention, memory,
output and query limits. Feasibility outranks valuation. Among equally
valuable feasible paths prefer the shorter path. This removes the fixed charge
for taking another thought while an answer could still improve. It may increase
work, so report latency and timeout rates. If a soft resource price proves
necessary, derive it later from a measured budget constraint and document
the trade separately. It is outside the two-source experiment.

### 4.6 Verification before any change to learning

First compute a read-only trace alongside the existing costs. Record
episode, lane, world and thought indices, event and target identifiers,
action, validity, raw poles, forecast before and after, realized target,
raw bit change, frozen means and scales, standardized contributions,
For, Against, net cost, assignment destination and resource counters.
Report missing forecasts explicitly. The trace must leave actions,
weights, random draws and exam scores unchanged.

| Check | Required result |
| --- | --- |
| Clock ordering and packing | 1.9, 1.10, 1.11, 2.0 sort in that order. Serial and packed lanes produce identical per-episode event records given the same history snapshots. No delay crosses documents. |
| Additional thought | Inserting ten unchanged forecasts consumes ten rounds. It adds no information, no world samples and no UCS credit. The next input has the same external predecessor. |
| Closed loop | A probability cycle of 1/4 → 1/2 → 1/4 produces −1 then +1 bit. Net raw gain is zero. The once-only baseline equals that of an unchanged path. |
| Recollection | Recalling the same pleasant memory, or equivalent copies, without changing the forecast creates no new benefit. A misleading retrieval produces positive raw cost. |
| Conditioned outcome | A followed by pleasure at B teaches A. Further thought at B cannot collect the same pleasure. Judged omission can extinguish the association. Unobserved outcomes cannot. |
| Answer and stopping | Exact silence, no target, incorrect silence and timeout remain distinguishable. A wrong suffix changes the appropriate content or decision score. `done` receives no duplicate terminal cost. |
| Whitening | Changing units by a positive constant and scaling the floor accordingly preserves standardized results. Constant histories stay finite. A first outlier cannot affect its own baseline. Resume restores the same next score. |
| Mixed affect and information | The worked encounter yields For = 1, Against = 0.5 and net −0.5. Reversing both standardized signs swaps the lanes. A missing channel cannot amplify the other. |
| Accounting | Across each encounter, assigned shares plus unassigned baselines equal the two-source value within numerical precision. Every enabled price has one disposition. An unknown term blocks migration until classified. |

Before a training experiment, inspect calibration, per-source and joint
distributions, clip frequency, the effect of rare UCS events, operator
selection and work per correct response. Compare the existing system,
external alone, internal alone and the equal blend on the same static
lessons. Use the same budgets and report exact trials, sentences, accuracy
by class, collapse, operator use and retention through 1.00. In particular,
check form recognition at 0.75, memory at 0.78, sign at 0.82 and the
previously successful isolated 0.90 and 0.94 probes. Preserve the distinction
between isolated results and certified consecutive age.

**Open decisions.** Choose the calibration procedure, history length,
variance floors and clipping bound from training evidence. Verify that
conditioning can assign delayed outcomes across world boundaries, that
the critic can represent signed returns, and that the resource limits
prevent stalling. Any implementation requires a separate review.


### 4.7 Codex implementation prompt

The following prompt records the scope of the implementation experiment.

```text
Implement the BasicModel proposal in doc/LessonPlan.md section 4, including
automatic storage at 0.78. Work test-first on a separate branch. Inspect
the BasicModel checkout and preserve existing work. Use focused commits so
each change can be compared with the preceding behavior.

1. Establish the baseline and add read-only event tracing. Account for each
   cost in section 4.5. Prove tracing leaves choices, weights, random draws
   and exam results unchanged.
2. Implement the two per-lane clocks and delays from section 4.1. Verify
   integer ordering through 1.10, rollover, serial/packed parity, checkpoint
   resume, episode resets and delayed credit without double payment.
3. Decouple episodic recording from the grammar menu. Implement automatic
   storage and voluntary recall exactly as specified in section 4.1. Test
   the recording path with store absent from the menu. Audit memory birth
   credit and delegated options. Verify actual writes and correct-source
   retrieval, not just the operator counts. Keep compatibility modes.
4. Implement calibrated IT scoring, live UCS accounting, running statistics,
   For/Against contributions and conserved decision credit from 4.2–4.5.
   Compare in shadow mode before enabling the new objective. Preserve
   local learning, resource limits and the existing baseline for comparison.
   Document calibration choices and unsupported signals. Never substitute
   arbitrary activation magnitudes for probabilities.
5. Run section 4.6 and the memory acceptance tests. Compare the three
   storage policies separately from the UCS/IT ablation. Use fresh training,
   identical static corpora and equal budgets. Keep graph execution out
   of the grammar. No target leakage, adaptive class weighting, seed
   selection, relaxed thresholds or skipped regression tests.
6. Run CPU tests and packed parity, then ArborStudio.local MPS/bf16/MLX
   speed_gate and age_gate in fresh output directories. Preserve
   output/school/corpus*. Stop at 1.00. Require STEADY >= 300 words/s,
   zero warm rebuilds and zero graphs. Report exact trials and sentences,
   per-class results, collapse, retention, clock and memory traces, and
   any failures. Separate isolated probes from consecutive certification.
   Update the spec with measured results and identify unresolved risks.
```

### 4.8 Experimental implementation

Run the school with the following independent controls. The existing
baseline remains the default. Certification still uses exact responses,
operator evidence and retention on the saved checkpoint. No pump operation
was added to a grammar menu.

| School switch | Behavior |
| --- | --- |
| `--dual-clock` | Hold the previous world observation on the delayed Order 0 inputs throughout all thoughts. Requires `perceptDelay`. |
| `--storage explicit` | Require voluntary storage and recall. The surprise threshold is 1. |
| `--storage assisted` | Keep the original menu and threshold 0 at school. |
| `--storage automatic` | Remove the voluntary store command. Enable a lane-local episodic bank when recall enters the menu at 0.78. |
| `--valuation baseline` | Retain the previous decision targets. |
| `--valuation shadow` | Collect the new measurements alongside the previous targets. |
| `--valuation ucs`, `it` or `blend` | Replace online operator targets with the indicated contributions. A single channel keeps its half weight. |
| `--trace-events` | Append detached receipts to `events.jsonl` next to `report.json`. Use a fresh run directory. |

#### What reaches the graph

A delay between decisions and a delay between sentences answer different
questions. Suppose the world presents A, then B, then C. On every round
of B the animal can compare B with A. On the first round of C it can
compare C with B. To recover A at C it needs a maintained representation,
a learned association or a memory read. A may never have met the surprise
threshold. Requiring a successful recall for an adjacent comparison would
make even A followed immediately by B depend on that threshold and on the
chooser.

Previously a pump supplied the preceding round's sensory sample to the
delayed percept columns. After looking at B once, it could see B on both
sides. [WorldDelay](../bin/Articulation.py) snapshots the predecessor by
percept identity, including rows absent from the current input.
[SentenceAttends](../bin/SentenceAttends.py) selects it by lane and
segment. [Order 0](../bin/Spaces.py) and the [inverse](../bin/GraphPump.py)
use the same delayed columns. This path carries the previous percept
field. It does not copy the predecessor's parse, answer or full reasoning
history. The current observation remains available through the sensory
bank. The existing symbolic observation and proprioceptive seats advance
once following each active joint decision. Repeated inputs consume distinct
world steps. New documents clear both predecessors.

The detached clock ledger gives decisions integer addresses, retains the
preceding decision witness for delayed outcomes and records the current
and previous observations. The graph reads its delays directly from
tensors. No JSON or teacher answer is an input to the graph. The corpus
loader retains an explicit validity bit. At 0.78 and 0.86 both the cue
and probe reward windows are judged during training. The first third gives
the cue +0.5, the second gives the probe +0.5, and the final third supplies
two measured zeroes. Distractors and exams remain unjudged.

#### What is stored

Automatic recording takes the first storable focused point after the
opening round with positive sensory surprise and either an atomic percept
or an admissible closed root. It records the point, original valence and
source world step. It uses the projection of a closed root, without a
durable copy of its syntax tree. The bank is local to the conversation.
Its slot count is capped by the smaller of the attention budget and LTM
capacity. There is one write per observation. A full bank rejects the
write. A recall selects the nearest earlier nonresident point by squared
distance. Resident capacity follows the working store, with the first
resident displaced on a tie. The stored point survives displacement.
With both automatic storage and `--dual-clock`, the closing symbolic field
is retained for one more world step. If voluntary recall matches that
sentence, the original focused point directs the command and its completed
symbolic field returns to descent. Earlier hits use their original point.
The closing field adds no new episode or reward. Neither temporary bindings
nor the previous parser stack are reinstalled.
A voluntary hit can affect descent and remembered poles on the next
ascent. The write itself creates no action, birth witness or affective
payment. The older policies use the durable memory path. This difference
in memory backend limits causal interpretation of comparisons.

In the action trace, `memory[0]` is 1 for an automatic commit, 0 after a
commit or when recording is off, and −1 through −4 for no positive
surprise, unstorable focus, incomplete root and full bank respectively.
Compatibility writes use 2 for explicit and 3 for assisted. `memory[1]`
is 0 without a read, −1 on a miss and positive on a hit. Positive values
are world indices for automatic storage and one-based bank rows for the
older policies. Only the automatic source index establishes that a hit
came from the cue at world step 2. The game cue is step 1.

#### Calibration and accounting

[Valuation](../bin/Valuation.py) uses an online frequency code trained
only after outcome settlement. Each forecast freezes its table at intake.
A supervised text outcome is the entire terminated string and byte start
position, with an explicit empty string for silence. Otherwise the target
is the next observed text and sparse scene together. Unseen targets,
numeric answers and unresolved last observations supply no IT credit.
The classifier uses the dominant focused coordinate and motor stroke
count. These are keys into empirical counts. They are never probabilities.
This readout estimates the chance of the requested response from the
current state. It cannot by itself certify that the motor actually emitted
a correct suffix. The separate exam checks the exact emitted response.

For N prior outcomes with V distinct values, the opening code uses
add-one probabilities with a reserved escape symbol, floor
`1/(N+V+1)`. Require 32 examples before scoring. For each state key,
count each training encounter at most once. With local total n, local
count c for an outcome and opening probability p, multiply p by
`1+c/(c+(n+16)p)`, then normalize over the vocabulary and escape.
Each forecast lies between half and twice its opening probability.
Report prequential log loss before and after thought. Rare targets and
weak predictive keys can leave the readout poorly calibrated.

Standardize against the previous 1,024 valid observations per channel
using population standard deviation. Require 32 prior observations and
a standard deviation of at least 0.01 valence units or 0.05 bits.
Clip at two standard deviations. These are experimental settings.
A simultaneous round reads one history snapshot. Evaluation and
stationary rehearsal cannot update it. A checkpoint preserves the
histories, frequency tables and pending witnesses. Evaluation reload
discards live episode state.

The online learner retains local motor supervision and inverse fitting.
Each eligible transition receives its share of IT. The critic backs up
the undiscounted remaining changes within the same encounter. A frozen
forecast bounds every suffix by two bits, hence at most 20 internal
units after the half weight and scale floor. The external contribution
is bounded by one. Divide targets by 21 for the bounded signed critic.
The ledger reports the original units. Legacy recorded effort, failures,
relief, recall and mental costs no longer feed this critic. The experiment
bypasses the old terminal, delegated option and birth settlements.
Parallel WFF credit is unsupported. Standalone animal motor training and
other training paths outside this school experiment retain their existing
objectives.

Use `python bin/ClockReport.py output/<run>/default` from BasicModel
to inspect workload, class scores, retention, raw and standardized
distributions, clipping, source hits and prequential loss. A positive
world index on the final probe has stronger evidentiary value than a
successful retrieval somewhere earlier in the episode.

#### One sentence back

`--stage previous_sentence` is an isolated diagnostic outside the age
chart. Use `--dual-clock` to test the world delay. The menu is the same
as at 0.70, with neither store nor recall. A solution must use information
across sentence boundaries. Success alone cannot identify which path
carried the information.

| Game | Example Trial (Input → Output) | What changes |
| --- | --- | --- |
| `cognize` at 0.70 | Say again · Aster · ? → Aster | A question sign requests the immediately preceding word. |
| `previous_sentence` | One back · ba mi · ba mu → ba mi · da mu → ba mu | The current two-sign message becomes the next response. The animal must retain B while emitting A. |
| `s1_store_recall` at 0.78 | Remember later · orb · eight distractors · neutral anchor → orb | The probe asks for the earlier cue. A one-step echo would return the last distractor. |

The diagnostic crosses four first signs with two second signs. At 48
trials, each current message has six equally frequent predecessors.
Train and test share adjacent pairs but hold out whole triples. Neither
the public game cue nor A has a target. The scorer checks B and C
separately. A prompted recall remains a content match, with no instruction
to retrieve the newest entry.

```sh
BASICMODEL_DEVICE=cpu MODEL_COMPILE=none BASIC_AUTOLOAD=0 PYTHONPATH=bin \
  .venv/bin/python bin/Teacher.py --school --gate --model data/MM_early.xml \
  --epochs 1 --patience 0 --batch-size 48 --stage previous_sentence \
  --dual-clock --trace-events --corpus output/clock-sentence-data \
  --output output/clock-sentence-dual
```

Both CPU controls, with the original pump delay and with the separate
world delay, trained on 48 trials and 192 sentences. Each returned
`da mi` on all 96 scored turns, 6/48 on B and 6/48 on C. Only the
`da mi` class passed (12/12). The other seven were 0/12. Both collapsed
and exercised look and activate. This is direct evidence that making A
available on the delayed columns alone did not teach the one-back rule.

A separate CPU run used patience 2 with a six-pass safety limit on the
same XML. Training errors were 84, 84 and 96 out of 96. The teacher
stopped after 144 trials and 576 sentences and kept pass 1. Its exam
score was still 12/96 with the same constant output. More practice under
this rule did not remove the collapse.

### 4.9 Measurements on the experimental branch

The GPU school comparisons use ArborStudio.local, MPS, bf16 and
`mlx-native`, batch 48, one fixed training pass and unchanged
certification criteria. The control and dual-clock chains used the
same static train and exam XML. Each started with fresh weights.
Activation and conceptualization precede the first memory lesson, so
neither chain could use voluntary recall. Trials and sentences include
rehearsal. A failed extension leaves the earlier certified checkpoint
intact.

| Delay and stage | Training trials / sentences | Exact | Collapsed | Correct by class | Exercised |
| --- | --- | --- | --- | --- | --- |
| Original, baseline 0.54 | 48 / 238 | 48/48 | No | Felix, cat and self each 16/16 | activate, done, look |
| Original, shadow pilot 0.54 | 48 / 238 | 48/48 | No | Felix, cat and self each 16/16 | activate, done, look |
| Original, blend 0.54 | 48 / 238 | 48/48 | No | Felix, cat and self each 16/16 | activate, done, look |
| Original, blend 0.58 | 96 / 406 | 8/48 | Yes | Ciao 8/8, dog and mat each 0/8, silence 0/24 | activate, done, look |
| Original, 0.54 retention | 0 / 0 | 32/48 | No | cat and self each 16/16, Felix 0/16 | activate, done, look |
| Dual, blend 0.54 | 48 / 238 | 48/48 | No | Felix, cat and self each 16/16 | activate, done, look |
| Dual, blend 0.58 | 96 / 406 | 8/48 | No | mat 8/8, Ciao and dog each 0/8, silence 0/24 | activate, done, look |
| Dual, 0.54 retention | 0 / 0 | 32/48 | No | Felix and self each 16/16, cat 0/16 | activate, done, look |

Both chains certified **0.54**. In the dual run, 644 training intakes
took 1,968 active rounds with 11 budget closures. All 24 measured UCS
values were −0.5, so external decision credit stayed at zero.
Of 304 supported IT measurements, 208 passed warm-up and variation
checks and 30 were clipped. The 105 supported answer forecasts averaged
2.716 bits at intake and 2.706 bits after thinking. For 199 supported
next observations the corresponding losses were 7.785 and 7.780 bits.
Another 63 answers and 277 next observations lacked support. These small
prequential differences do not establish a well-calibrated predictive
model. The separate delay made adjacent evidence available without
solving the match task or preventing forgetting.

#### Clock and memory checks

The CPU tests inspect the delayed Order 0 evidence and preceding symbolic
state as they enter each pump, with storage and recall absent from the
menu. Both serial and packed lanes held the same external predecessor
through the second sentence. A forced retrieval in a separate two-turn
test restored the closing symbolic field exactly. Shadow tests paired
the random stream with the control and compared training choices,
parameters, exam responses and the subsequent RNG state.

The source checker caught a separate serial exam bug. A closed lane
advanced its bank clock again on padding while other lanes were active.
A live-lane mask now guards both the timestamp and closing field.
The affected automatic retrieval exams were rerun on the trained weights.
The source audit rejects a duplicate commit, a hit before the write
or a same-step hit.

On the isolated dual-clock 0.78 exam, the configured model wrote all 48
cues. Of 1,192 voluntary recall attempts, 504 hit an earlier record and
688 missed. All 48 conversations retrieved the cue before the probe.
None retrieved it at the final probe. All responses were `orb`.
During training, 16 of 48 conversations retrieved the cue at least once
and eight did so at the probe. This is a test of content matching across
many observations. The single previous-sentence field alone cannot retain
the cue through that delay.

#### CPU verification

The combined CPU run included the conditioning, affective transfer,
decoupled school, clock and packed reconstruction suites with slow and
large cases enabled at full work. It reported 134 passes and four
failures without skips. All four also failed in separate runs at the
preserved pre-implementation commit `efebf564e`. The short CPU
`cognize` school run failed exact qualification. All three forced
reconstruction layouts failed the assertion that the root carries one
of the input word stamps. Packed reconstruction parity remains unverified.
The added inactive-lane regression and the rest of
`test/test_biological_clocks.py` passed together (18 tests).

#### Storage and valuation controls

These isolated 0.78 runs used identical XML, 48 training trials and
478 training sentences per run, 48 exam trials and 552 exam sentences.
The first three rows hold the original graph delay and baseline
valuation fixed. The final three rows vary valuation with automatic
storage and the original delay. A hit refers to a successful
read. Cue columns count distinct conversations. Automatic source
identities allow those counts. The compatibility bank supplies a row
number without the corresponding world identity.

| Storage / decision signal | Training writes | Training hits | Training cue hits anywhere / at probe | Exam hits / attempts | Exam cue hits anywhere / at probe | Ready U / I in training | Exact | Exam operators |
| --- | ---: | ---: | --- | --- | --- | --- | --- | --- |
| explicit / baseline | 91 | 278 | unknown | 0 / 0 | unknown | 48 / 52 | 16/48 | activate, done, look |
| assisted / baseline | 155 | 297 | unknown | 2864 / 2864 | unknown | 48 / 52 | 16/48 | done, look, recall |
| automatic / baseline | 96 | 107 | 46 / 0 | 0 / 0 | 0 / 0 | 48 / 52 | 16/48 | activate, done, look |
| automatic / ucs | 133 | 63 | 19 / 3 | 504 / 1192 | 48 / 0 | 48 / 0 | 16/48 | done, look, recall |
| automatic / it | 150 | 69 | 20 / 6 | 0 / 0 | 0 / 0 | 48 / 0 | 32/48 | activate, done, look |
| automatic / blend | 123 | 66 | 21 / 8 | 0 / 0 | 0 / 0 | 48 / 0 | 16/48 | activate, done, look |

All six exams failed. Five gave only `orb`, scoring 16/16 for that
class and 0/16 for each of `arc` and `dot`. The IT-only run gave
`orb` and `dot` correctly, missed every `arc` and had a largest response
share of 50%. It did not collapse or exercise recall. Its IT history
never passed the variance gate, so this difference cannot be attributed
to learned IT credit. The same limitation applied to the original-delay
UCS and blend runs. The baseline readiness counts describe the shadow
measurements only. Five IT outcomes passed the checks in the separate
dual-clock memory probe.

The assisted run made 2,864 successful exam reads without identifying
the requested answer reliably. A bank hit alone is weak evidence. In the
automatic UCS run the corrected source trace verified all 48 cue hits,
but none at the final probe. Rechecking both affected exam checkpoints
with padding masked gave identical answer records. Tests did not train
on exam targets. The comparison has one fresh initialization per
condition. It is insufficient to establish a causal accuracy improvement.

#### Isolated probes through 1.00

Each row starts fresh with the dual delay, automatic storage policy
and blend selected. These are independent probes. They cannot advance
certification or establish retention. The reported collapse check is
unchanged. With two classes its strict cutoff exceeds the largest
possible share, so inspect the largest share separately.

| Age and lesson | Trials / sentences | Exact | Qualified | Collapse / largest share | Accuracy by class | Exercised |
| --- | --- | --- | --- | --- | --- | --- |
| 0.62 s1_visualize | 48 / 144 | 48/48 | yes | no / 33.3% | bell, flash, rug 100% | activate, look |
| 0.66 s1_imagine | 48 / 192 | 0/48 | no | yes / 66.7% | silence, glow, shade, stripe 0% | activate, done, look |
| 0.70 cognize | 48 / 144 | 2/8 | no | yes / 100.0% | Aster, Linden, Sorrel 0%, Beryl 100% | activate, look |
| 0.75 recognise a form | 48 / 144 | 1/8 | no | yes / 100.0% | silence, Aster, Linden, Sorrel 0%, Beryl 100% | activate, look |
| 0.78 s1_store_recall | 48 / 478 | 16/48 | no | yes / 100.0% | arc, dot 0%, orb 100% | done, look, recall |
| 0.82 s1_sign | 48 / 144 | 0/48 | no | no / 100.0% | ring, wave 0% | done, look, sign |
| 0.86 s1_implies | 48 / 192 | 16/48 | no | yes / 100.0% | hub, pip 0%, rim 100% | look, recall |
| 0.90 s1_act | 48 / 144 | 48/48 | yes | no / 33.3% | hum, nod, tap 100% | done, implies, look |
| 0.94 s1_noun | 48 / 192 | 38/48 | no | no / 54.2% | cup, pen 100%, key 37.5% | done, implies, look |
| 0.98 s1_nothing | 48 / 144 | 0/48 | no | no / 100.0% | false, true 0% | done, implies, look |
| 1.00 echo | 48 / 96 | 0/19 | no | yes / 100.0% | all 19 signs 0% | done, implies, look |

The two qualifying isolated probes were 0.62 and 0.90. At 0.82 the
chooser issued 528 sign operations. The constant response persisted.
At 0.94 it missed ten key trials and did not exercise noun. The 0.90
qualification follows the existing motor criterion. It gives no evidence
that the grammar selected an act command.

[Machine-readable results](ClockResults.json) include the corpus hashes,
operator counts, per-class scores, retention tests and distributions.
`chain` and `dual` are consecutive school results. The `probe-` entries
are independent. `memory-final` is the automatic storage baseline.
The earlier pilot preceded the residency and padding fixes and is
excluded from the comparison. The CPU controls use `cpu-sentence-` keys.

#### Throughput

The standalone ArborStudio.local speed gate measured 325.00 words/s
before implementation and 321.14 words/s afterward. The final steady
window processed 8,859 words in 27.586 seconds across nine bricks, with
zero program rebuilds, zero MLX rebuilds and zero graphs. It passed the
300 words/s threshold. This is the standard speed recipe. It does not
measure the overhead of the opt-in school trace, calibration or dual
delay during training.
