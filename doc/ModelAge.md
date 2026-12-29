# ModelAge

A model has a mental age: one number, in years, determined by the assessment
(`bin/Assessment.py`). The age says which tasks the model has learned. It is
a parameter of the model and of its XML, and the assessment is the only thing
that writes it.

The age exists so that a test is run only against a model that is ready for
it. A test of understanding or identity asks the assessment for a mental age.
If the model is younger, the test reports that the model is not qualified at
that age, and does not count as a failure of what the test set out to
measure.

## How to read the chart

Each row is a task with the age at which it is counted as learned. The ages
follow the age at which a child learns the same thing. A model's age is the
greatest measured age with every measured row at or below it passed.

A model here takes the words of a sentence in order and says them back. That
is nearer to a child hearing and repeating than to a child reading print, and
the ages are set accordingly.

Every row is measured the same way: an input is given to the model and its
own output is read. There is input, there is reconstruction, and there is
output; nothing reaches into the model to set or to read what is inside it in
order to decide a row. Saying words back and reading them
in order is mostly animal cognition, and understanding of a higher order is
human cognition, but that is a description of the tasks and not two ways of
measuring them.

What decides a row is the output: the answer the model returns. What teaches
the model is more than that. A training step charges two costs together, the
reconstruction of the input (R) and the answer against the answer that was
supplied (A), and it keeps and credits a reading by R + A
([Training](Training.md#what-questions-and-the-two-primary-costs),
[GradientFlow](GradientFlow.md)). An answer is said only from a thought the
model has concluded; with no conclusion it is silent. Where no generate rule
and no thought operator runs, as in the echo lesson, the answer is one
output: the conceptual field as it stands at `done` reversed once through the
percept pyramid. So a row can fail in
two places: the input is not put back, or the model has nothing concluded to
say.

The column "Basis" says where the age comes from:

- *sourced*: a published norm or study, listed under Sources. Published ages
  are ranges and differ between sources; the chart takes a point inside the
  range.
- *estimate*: no source was found in the check; the age is a
  judgement and may move.

The column "Measured by" names what the assessment measures. "None yet" means
the row has no test: it is in the chart because it may serve as a sub-goal
when a later task has to be broken down.

## The chart

### Before words

| Age | Task that must be learned | Basis | Measured by |
| ---: | --- | --- | --- |
| 0.70 | A thing is kept when it is out of the look (object permanence). Peekaboo: a thing that goes away and comes back is one identity, made when it was first there and reactivated when it returns | sourced: search for a fully hidden object at 8 to 12 months (Piaget); looking-time evidence from 3.5 months (Baillargeon) | the ladder's rung "one word"; the peekaboo itself (the thing, a gap, the thing again, one identity) is not yet a test. For a model that takes images: the thing is hidden behind one of several objects and the model chooses where it is |
| 0.75 | A heard form is said back as a form, with no meaning asked | estimate | none yet |

### Things that go on existing

| Age | Task that must be learned | Basis | Measured by |
| ---: | --- | --- | --- |
| 1.75 | A thing that is moved while out of the look is expected where it was taken (invisible displacement). Two stories with the same last question: Felix goes into a box and the box is moved; Felix leaves the box and then the box is moved | sourced: Piaget's sixth stage, 18 to 24 months | none yet. It needs a world in which a thing keeps a place while unseen, which the model does not have; in words it also needs "where" answered |

### Single words

| Age | Task that must be learned | Basis | Measured by |
| ---: | --- | --- | --- |
| 1.00 | A word is said back (the echo test) | sourced: first word at 10 to 14 months | each word alone as the input and as the supplied answer; the answer the model returns spells the word |
| 1.50 | Ten words are said back; a thing is named by one word | sourced: at least ten words at 18 months | the rung "Felix" |
| 1.70 | Twenty words are said back | sourced: between ten words at 18 months and fifty at 24 | the rung "twenty words" |
| 2.00 | Fifty words are said back | sourced: about fifty words at 24 months, then a spurt | none yet |

### Words together

| Age | Task that must be learned | Basis | Measured by |
| ---: | --- | --- | --- |
| 1.50 | Two words are said back in order as a sequence, with no understanding asked | estimate: a child repeats two words before it combines two of its own | none yet |
| 1.75 | Two words are taken in order and said back as a sentence | sourced: two-word combinations at 18 to 24 months | two-word sentences, read in order and stopped at the end |
| 2.00 | A noun and a verb (who did what) | sourced: Brown's stage I, 12 to 26 months | the rung "Felix ran" |
| 2.00 | A property and a thing ("fast cat") | estimate: among Brown's stage I relations | none yet |
| 2.25 | "What" is answered | sourced: "what" before 2;02, then "where" (Wong and Ingram 2003) | "what is cat ?" |
| 2.50 | A sentence of three words is taken in order and stopped | sourced: Brown's stage II, mean length 2.0 to 2.5 at 27 to 30 months | the lesson's three-word sentences |
| 2.50 | "in" and "on" | sourced: Brown's morphemes 2 and 3, 27 to 30 months | none yet |
| 2.50 | Two unrelated words are said back in order | sourced: span tests are usable from 2.5 years | the stage `reading_two` |
| 2.50 | "Where" is answered | sourced: follows "what" | none yet |
| 2.50 | More than one ("cats") | sourced: Brown's morpheme 4 | none yet |
| 2.75 | A thing is named in a sentence with "is" | sourced: the uncontractible copula, Brown's morpheme 7, 27 to 39 months | "This is Felix." |
| 2.75 | A relation of place in a sentence | sourced: "on" and the copula | "cat is on mat" |
| 3.00 | A determiner | sourced: articles, Brown's morpheme 8, 28 to 46 months | the rung "the cat ran" |
| 3.00 | A sentence of four words is taken in order and stopped | sourced: sentences of 3 to 4 words at 3 years | the lesson's four-word sentences |
| 3.00 | "Who" is answered | sourced: "what", "where", "who" come before "how", "why", "when" (Bloom and others 1982) | "what sleeps ?" stands nearest |
| 3.25 | A pronoun for a third person ("he") | sourced: pronouns used more consistently at 3 years | the rung "he ran" |
| 3.25 | A determiner, an adjective, a noun and a verb | estimate | the rung "the fast cat ran" |
| 3.50 | Three unrelated words are said back in order | sourced: a span of three or less is still common at 5 | none yet |
| 3.50 | "Why" and "how" are answered | sourced: later than "what", "where", "who" | none yet |
| 4.00 | A sentence of five or six words is taken in order and stopped | sourced: sentences of 5 to 6 words at 4 years | the lesson's longest sentences, and held out |
| 4.25 | An adverb | estimate | the rungs "Felix ran quickly" and "the fast cat ran quickly" |
| 4.50 | One thing is compared with another ("bigger than") | estimate | "x is bigger than y" |
| 5.00 | Four unrelated words are said back in order | sourced: mean forward span about four items at 5 years | the stage `reading_four` |

### Counting

| Age | Task that must be learned | Basis | Measured by |
| ---: | --- | --- | --- |
| 2.75 | "One" is told from more than one | estimate: the one-knower of Wynn's levels; the levels are sourced, their ages were not found | none yet |
| 3.00 | The counting words are said in order, to "4" | estimate | one counting word for each word of a sentence |
| 3.25 | "Two" and "three", each learned in turn | estimate: two-knower and three-knower | none yet |
| 3.50 | Singing: a counted sequence with a number left out is said whole | estimate; the task is still to be talked through | none yet |
| 3.75 | Each thing is counted once, and the last word said is how many | estimate: the cardinal-principle knower | counting, with each word looked at once |
| 4.50 | The counting words are said in order, to "10" | estimate: "counts to 10" is on the CDC's list for 5 years as recalled; the page's wording was not confirmed in the check | counting, to "9" |
| 5.00 | Counting on request with nothing to count: "Please count from one to 15" | estimate | none yet |
| 5.00 | What comes after a counting word, asked anywhere in the list | estimate | none yet |

### Forms and logic

These rows are things the model does today that the other groups do not
cover. Their ages are estimates.

| Age | Task that must be learned | Basis | Measured by |
| ---: | --- | --- | --- |
| 0.75 | A known word is recognised by its form, and is not seen inside a longer word that only shares its letters | estimate: familiar word forms are recognised before the first word is said | `test/test_item17_forms.py` |
| 2.25 | "Not": what is absent is told from what is present | estimate | the and, or, not certificates of the Sigma and Pi layers |
| 3.00 | "And" and "or" over two properties | estimate | the same certificates |
| 6.00 | One or the other but not both (exclusive or) | estimate: a rule over two features at once is late in children | `test/test_mm_xor.py`, the standing gate |

### Piaget concrete & formal operational (6.5–12.0)

| Age | Task that must be learned | Basis | Measured by |
| ---: | --- | --- | --- |
| 6.50 | Class inclusion ("more roses or more flowers?") | sourced: Piaget concrete-operational transition | `piaget class inclusion` (`age-chart.json` + `AssessmentStages.py`) |
| 7.00 | Conservation of number and quantity under rearrangement | sourced: Piaget concrete operational stage (6–7 yrs) | `piaget conservation` |
| 7.50 | Seriation and transitive ordering (`A > B, B > C`) | sourced: Piaget concrete operational stage | `piaget seriation` |
| 8.00 | Reversibility and inverse operations (`+b/-b`, `*b//b`) | sourced: Piaget concrete operational stage | `piaget reversibility` |
| 9.00 | Spatial perspective taking (left/right reversal from behind) | estimate: Piaget three-mountains / perspective | `piaget perspective` |
| 10.00 | Area invariance and part-whole fractions | estimate: upper elementary concrete operational | `piaget fractions` |
| 11.00 | Simple analogical reasoning (`A:B::C:?`) | estimate: relational mapping across words, numbers, and intensity | `analogical reasoning` |
| 12.00 | Proportional reasoning and balance-beam ratios | sourced: Piaget formal operational stage (~12 yrs) | `piaget proportions` |

### Standardized quantitative exams (SSAT, SAT, GRE: 13.0–22.0)

| Age | Task that must be learned | Basis | Measured by |
| ---: | --- | --- | --- |
| 13.00 | SSAT arithmetic, percent, GCD/LCM | estimate: middle-school SSAT quantitative | `ssat quantitative` |
| 14.00 | SSAT pre-algebra, linear equations, plane geometry | estimate: middle-school SSAT quantitative | `ssat algebra` |
| 14.50 | Kindness, compassion, and Golden Rule reciprocity | estimate: prosocial / spiritual ethics assessment | `kindness and reciprocity` |
| 16.00 | SAT Heart of Algebra (systems, linear functions) | estimate: high-school SAT quantitative | `sat algebra` |
| 17.00 | SAT Problem Solving & Data Analysis (probability, growth) | estimate: high-school SAT quantitative | `sat data and probability` |
| 18.00 | SAT Advanced Math, Geometry & Trig (quadratics, Pythagoras) | estimate: high-school SAT quantitative | `sat advanced math` |
| 20.00 | GRE Quantitative Comparison (`A`, `B`, `equal`, `cannot`) | estimate: college / graduate GRE quantitative | `gre quantitative comparison` |
| 21.00 | GRE discrete probability & combinatorics (`C(n,k)`, inclusion-exclusion) | estimate: college / graduate GRE quantitative | `gre combinatorics and probability` |
| 22.00 | GRE college math (derivatives, integrals, 2×2 det, mod, logic) | estimate: college / graduate GRE quantitative | `gre college math` |

For the full multimodal stage battery (including Piaget scalar/scene translations, analogical reasoning, local MNIST digits, synthetic 8×8 digits and letters, SHRDLU-style Blocksworld, two-stage embodied mirror self-recognition — digit `1` moved by familiar `act()` channels vs. unseen motor channels in the mirror half — kindness/compassion, and parametric SSAT/SAT/GRE generators), run `bin/Assessment.py --list-stages`, `bin/Assessment.py --stages --band piaget|visual|self|exams|all`, `bin/Assessment.py --mnist`, or `bin/Assessment.py --mirror` (implemented in [AssessmentStages.py](../bin/AssessmentStages.py)). Multi-step reasoning (generalizing over numbers, properties, and simple proofs) belongs in [SyntheticMath.py](../bin/SyntheticMath.py). See [CorpusSurvey](CorpusSurvey.md) for dataset choices.

## Metal Baby's age today

Assessed age tracks the highest row in [age-chart.json](../data/lessons/age-chart.json) with all lower measured rows passing (default target for `Teacher` + `Assessment` Stage 1 is advancing from `0.70` to `2.00`).

| Age / Stage | Status (early rows updated 2026-12-17) | Notes |
| --- | --- | --- |
| `0.70` (object permanence) | **Pass** | 8/8 delayed answers on the reserved names |
| `0.75` (recognise a form) | **Pass** | Verified by [test_item17_forms.py](../test/test_item17_forms.py) |
| `1.00` (single-word echo via `act()`) | **Pass** | [Fresh single-pump student](Testing.md#tracing-voluntary-speech-on-arborstudio-2026-12-17) scored 19/19 after reload on ArborStudio. Felix remains 10/11 |
| `1.50` (reciprocal naming: word ↔ intensity/pixel) | **Open** | Activation-only basic Π + L1-ball budget + non-negative Σ eliminate Order-1/2 saturation; matched vs. unmatched pair separation still improving |
| `1.75–5.00` (reading order / grammar) | **Partial** | `test_reading_pretraining.py` passes with held-out reading order; sentence-level `act()` emission remains open |
| `6.00` (exclusive or) | **Pass** | Standing XOR gate ([test_mm_xor.py](../test/test_mm_xor.py)) |

## Operator ages and test prerequisites

A test belongs at the earliest stage where the student can understand the
instruction, perform the intended operation and give the required response.
List the operations needed for **each step**, including any supplied context.
A task can introduce one new skill once its prerequisites have been demonstrated.
If the age of a prerequisite is unknown, flag it for review.

### Current introduction schedule

These are the 54 names in [operator-ages.json](../data/lessons/operator-ages.json),
grouped by [execution tier](../bin/OperationSeats.py). Each operator has a
distinct floating-point age so operators can be introduced and tested one at
a time instead of in coarse batches.

The primary division separates **Animal Cognition (`< 1.50`)** — non-recursive,
flat-field, single-time, Peircean signs (`implies`) and general Mind passes
(`conceptualize`, `cognize`, `visualize`, `imagine`) — from **Human Cognition
(`>= 1.50`)** — symbols, multi-time verbs (`verb` before irregular `surface`),
order-hierarchy traversal, and recursion. Planned grammar replacements:
`is-a` → `equals()`, `has-a` → `comprises()`, `infer` → `implies()`.

| Chart age | WFF operations | Thinking and control operations |
| ---: | --- | --- |
| 0.54 | — | `activate` |
| 0.58 | — | `store`, `remember`, `forget` |
| 0.66 | — | `conceptualize` |
| 0.70 | — | `cognize` |
| 0.74 | — | `visualize` |
| 0.78 | — | `imagine` |
| 0.82 | — | `sign` |
| 0.86 | `implies` | — |
| 0.90 | — | `act` |
| 0.94 | — | `noun` |
| 0.98 | `nothing` | — |
| 1.02 | `everything` | — |
| 1.06 | `not` | — |
| 1.10 | — | `measure` |
| 1.14 | `intersection` | — |
| 1.18 | `union` | — |
| 1.22 | `complement` | — |
| 1.26 | `overlap` | — |
| 1.30 | `underlap` | — |
| 1.34 | `connected` | — |
| 1.38 | `boundary` | — |
| 1.42 | `conjunction` | — |
| 1.46 | `disjunction` | — |
| 1.50 | — | `interpret` |
| 1.55 | — | `symbolize` |
| 1.65 | `define` | — |
| 1.80 | — | `verb` |
| 1.85 | — | `bind` |
| 1.90 | — | `pending` |
| 1.95 | `modifier` | — |
| 2.05 | `surface` | — |
| 2.15 | — | `swap` |
| 2.50 | `part` | — |
| 2.55 | `whole` | — |
| 2.60 | — | `parts` |
| 2.65 | — | `wholes` |
| 2.70 | — | `extend` |
| 2.75 | — | `intend` |
| 2.80 | — | `apply` |
| 2.85 | `is-a` | — |
| 2.90 | `has-a` | — |
| 2.95 | — | `lift` |
| 3.00 | — | `lower_unary` |
| 3.05 | `non` | — |
| 3.20 | `internalIdentity` | — |
| 3.30 | `externalIdentity` | — |
| 3.40 | `referentialIdentity` | — |
| 3.60 | `add` | — |
| 3.70 | `subtract` | — |
| 3.85 | `multiply` | — |
| 4.00 | `divide` | — |
| 4.25 | — | `intuit` |
| 4.50 | — | `infer` |

At 0.58, `s1_store_remember` requires both `store` and `remember` in the round log.
`store` records a clause subject to the per-sentence budget. `remember` primes
matching memories and brings the strongest resident idea into STM. `forget`
reduces priming without erasing the idea. It opens at the same age and is
optional for this lesson. Sleep favors low-weight memories for eviction.

The initial echo lesson supplies `look`, `done` and `act` (`enqueue` is retired into `<retired>` in [complete.grammar](../data/complete.grammar); salient `look` intake stages implicitly into STM).
The grammar calls the `lower_unary` implementation `lower`. The registry
also contains `assertPart`, `equal`, `generic`, `project`, `inferBackward`
and `marker` without a chart age. The [grammar audit](plans/2026-12-23-operator-seat-audit.md)
also includes `change`, `exist`, `gain`, `isEqual`, `isPart`, `isTrue`,
`null`, `preposition`, `product`, `sum` and `synthesize` without ages.
Do not assume these are available from birth.

### Reading a test for its prerequisites

| Presentation and intended task | Structure and demand | Placement decision |
| --- | --- | --- |
| Repeat “Felix” | Reproduce one form and stop. No referent is required. | Keep as a 1.00 echo. |
| Repeat “This is Felix.” | Reproduce a sequence. The demonstrative can be copied without identifying an object. | Test ordered echo separately from comprehension. |
| “This is Felix.” while pointing to an unfamiliar object | The demonstrative is the subject. The copula connects it to a proper name. Ground the point in perception, bind the referent and establish the naming relation. | Requires a perceived object and a new definition. Flag any placement before the chart introduces `define`. |
| “What is this?” after that introduction | The interrogative requests the missing identification. Resolve the demonstrative again, retrieve the name and produce it. | The complete exchange inherits the definition step. On this schedule 3.75 is a lower bound for review, not a validated age. Text alone omits the pointing target. |
| “What is this?” about an already named object | Same syntax. The naming relation already exists. The student must still locate the intended object, interpret the question and retrieve its name. | Evaluate separately from learning a name. The chart lacks a specific age for grounded pointing. |
| “It barked” after two animals were introduced | Resolve the subject pronoun against two maintained identities using predicate knowledge. | Defer until single-reference resolution and the relevant predicate knowledge are established. |

A useful check is to change the object while keeping the words fixed.
If the expected answer changes, an echo test cannot measure the skill.
Likewise, the word “is” alone cannot tell us whether a sentence defines
a name, asserts membership or describes a property.

## Next barrier and assessment triage

**Pending curriculum correction.** The current chart still presents the
Felix exchange at 1.50. Use an explicit ceiling of 1.00 for early students
until the inappropriate presentation is moved.

Acceptance teaches and reassesses until a task stalls, a lesson is missing
or the chart ends. Each assessment stops at the first incomplete age group,
including its peer measures. Only an explicit `--target` caps the age on
both the original student and reload. In `gate.json`, `next_barrier`
identifies the first group above the certified age. **Unassessed** means
the student has no score there. A failed or unavailable task has a
different status. A full assessment still presents the full chart.

**After 1.00, isolate naming one perceived object.** The chart calls the
1.50 row Felix. Ten cases repeat earlier echoes. The remaining case gives
“This is Felix.” and asks “What is this?” without a sensory referent.
Success can come from repeating the last word. Failure could involve
the question, reference or retrieval. Neither outcome isolates naming.

For the next diagnostic, first vary a single perceived object while keeping
the instruction fixed. Verify that the response tracks the stimulus on
changed trials. Then ask for its taught name with no name present in the
input, counterbalancing the labels across students. Record perception,
naming and delayed retention separately. Keep the existing certificate
until the replacement is agreed. An absent stimulus, two competing objects
and two competing discourse antecedents each introduce a different task.

### What the current tasks measure

Run `PYTHONPATH=bin:test .venv/bin/python test/audit_age_chart.py` for the
[chart](../data/lessons/age-chart.json) and the corresponding practice
rows. The audit compares context, input and prompt together, without
running a student. A repeated case can test retention. A conflicting key
requires a distinguishable instruction. The separate
[developmental stages](../bin/AssessmentStages.py) do not automatically
become chart prerequisites by appearing in the practice dictionary.

| Current age or test | Additional demand or confound | Proposed isolation |
| --- | --- | --- |
| 0.70 one word | Delayed text recall under two questions. The context already supplies the answer. | Report delayed recall separately from tracking an occluded object. |
| 0.75 recognise a form | Four matching echoes and four near matches requiring silence. | Separate sensitivity to the changed form from learned motor silence. |
| 0.75 object permanence stage | Location questions and verbal left/right responses require language. The brightness question adds recall of an intensity. | Start with a nonverbal choice of the hidden location. |
| 1.25–1.45 indexical stages | The perception case repeats the answer intensity at query time. The 1.35 case requires retaining two associations and choosing between them. The naming case adds a question or a named context. | Check perception on changed stimuli, then single-object naming. Defer competing references until the older curriculum. |
| 1.50 magnitude and 1.75 displacement stages | “First”, “second”, “brighter”, “where” and spatial labels can fail independently of comparison or tracking. | Compare sensory selections with verbal answers separately. |
| 1.70 twenty words | Nineteen repeated echoes and one new echo. | Separate retention from vocabulary growth. |
| 1.75 two words | Six ordered echoes. Opening an operator does not establish mastery of its meaning. | Score order and stopping only. |
| 2.25 not and 3.00 and/or | Explicit Boolean truth tables require facility with true/false labels. | Separate rejection and everyday combination from formal logic. |
| 2.75 This is Felix. | One case repeats the earlier naming question. Both point without a stimulus. | Test sentence understanding after grounded naming. |
| 3.00–4.50 counting | Echo and counting share 13 identical presentations with different answers. “Felix.” counts as two units. | Give counting its own instruction in practice and assessment. Specify whether punctuation counts. Separate recitation from cardinality. |
| 3.25 he ran and the separate Stage 5 diagnostic | One antecedent in the chart. Stage 5 requires choosing between two using learned predicate evidence against recency. | Establish single-reference comprehension first. Defer Stage 5 until the student has the relevant concepts and relations. No exact age is assigned here. |
| 6.00 exclusive or | The row requires a two-input numerical model. A text student cannot receive the presentation. | Resolve the modality mismatch before interpreting the age ceiling as a learning failure. |

## Age admission

Run `make age_gate` to measure how far a fresh student gets. The 1.00
minimum is a regression floor on reload. Training continues after that
age with two attempts per unmet task. A passing gate can report an
exhausted lesson. Check `achieved_age`, `next_barrier` and `scores` together.
For measurement without a minimum, omit `--min-age 1.00` from the
[Teacher](../bin/Teacher.py) command below. Use `--target 1.00` as well
only for a deliberately capped diagnostic.

```sh
.venv/bin/python bin/Teacher.py --gate --model data/MM_early.xml --min-age 1.00 --epochs 2 --output /tmp/age-run
```

Use a new directory for each run. The gate writes a lesson history to
`report.json` and a reload receipt to `gate.json`. It returns a nonzero
status if the restored student falls short or the checkpoint fails to
reproduce its assessment. `speed` measures comprehension in sentences per
second. `chart_speed` measures scored cases per second, including their
preceding observations. `wall_seconds` includes education and reload.

For training without admission, replace `--gate --min-age 1.00` with
`--target 1.00`. Review is on by default. `--batch-size 1` selects serial
presentations. Wider batches share optimizer steps, so they can learn
differently. Lessons write `student.xml` in the
result directory for both training and certification. Use that XML with
`Assessment.py --model` when loading the checkpoint, since the expectation
and delay buffers include the stream width. Supply
`--local-root` with a frozen speech assembly to include the course's
transcript and counting reinforcement. `--reading` selects reading-order
pretraining. With no age or reading mode, the CLI runs the full curriculum.

## How the tasks are taught

`Teacher.py` teaches tasks in chart order (`age-chart.json`), advancing only when a row's answer-level measure passes:

1. **Echo & naming (`1.00–1.50`):** say single words back and bind word ↔ sensory intensity/pixel symmetrically.
2. **Sequences & reading (`1.50–3.00`):** hold word order, read sentences, answer simple *what/where/who* questions, and stop at sentence end.
3. **Counting & relations (`2.75–5.00`):** count words once, compare magnitudes, and apply mereological/logical operators.

Each passed row unlocks its declared `opens` operators (`enqueue`, `act`, `surface` at `1.00`; `symbolize`, `interpret` at `1.50`; `bind`, `noun`, `verb`, `swap`, `compound` at `1.75`; `ask`, `not`, `remember`, `imagine` at `2.00`; `part`, `whole` at `2.50`; `add`, lattice/graph ops, `activate`, `store`, `apply`, `cognize` at `2.75`). Reading and counting share one weights/delimiter mechanism where every non-padding byte is a candidate unit ([ModelLoop](ModelLoop.md#attention)).

## Status

The model stores its assessed age in the checkpoint. A fresh model starts at
the age supplied by its XML. `Assessment.assess_age(model)` presents the chart
without training and reads the answers returned by that instance. It awards
the greatest measured, passed age below the first age with a failed or
unavailable measure. Passing through 3.25 and failing at 3.75 earns 3.25.
An age group with no measurement awards no age. Use `all_rows=False` to stop
after the first unmet age group.

Reading pretraining measures the chronological order of the occurrences that
reach grammar. The trainer then asks `Assessment.assess_age` to assign the
age from answers before writing a reader checkpoint. A reader can attain
perfect order and receive age zero. Saved-model comprehension tests declare
their prerequisite with `requires_mental_age` and the name of a chart row.
During setup Assessment compares the authenticated checkpoint's stored age
with that row's age. An unmet prerequisite is reported at setup, before the
behavioral assertion. A checkpoint with a missing or invalid age cannot
qualify. Producers of these checkpoints must run the assessment before save,
since the XML supplies a fresh model's initial age.

The presentations in `bin/AgeChart.py` include asking which name was present
after the input has gone, distinguishing familiar and unfamiliar forms, and
answering truth tables. The 1.00 row presents the 19 unmarked words to the
same weights and reads the returned answers. The assessment has no teaching
or nomination phase.


## Sources

- Brown's stages and the fourteen grammatical morphemes (ages added by later
  authors, not by Brown):
  <https://jcu.pressbooks.pub/app/uploads/sites/16/2024/12/Brown‘s-stages-of-language-development.pdf>,
  <https://www.csun.edu/~vcoao0el/de361/de361s61_folder/tsld016.htm>
- First words, vocabulary at 18 and 24 months, two-word combinations:
  <https://www.healthlinkbc.ca/living-well/parenting/parenting-toddlers-12-36-months/toddler-growth-and-development/toddlers-1>,
  <https://myhealth.alberta.ca/Health/pages/conditions.aspx?hwid=ue5419>,
  <https://www.chla.org/blog/advice-experts/learning-talk>
- Sentence length and pronouns at 3 to 5 years:
  <https://www.healthlinkbc.ca/healthwise/speech-and-language-milestones-ages-3-5-years>
- Object permanence: <https://www.simplypsychology.org/object-permanence.html>,
  <https://britannica.com/science/object-permanence>
- Invisible displacement (Piaget, *La construction du réel chez l'enfant*,
  chapter 1; the link was not opened in a check):
  <https://www.fondationjeanpiaget.ch/fjp/site/textes/VE/JP37_CdR_Intro_Chap1.pdf>
- The order of question words: <https://core.ac.uk/download/210883054.pdf>
  (reviewing Bloom, Merkin and Wootten 1982, and Wong and Ingram 2003)
- Number-knower levels (Wynn 1990, 1992):
  <https://sites.socsci.uci.edu/~lpearl/courses/readings/SarneckaWright2013_ExactNumber.pdf>,
  <https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10598441/>
- Counting milestones: <https://cdc.gov/act-early/milestones/5-years.html>
- Forward span in young children: <https://pmc.ncbi.nlm.nih.gov/articles/PMC4310560>
