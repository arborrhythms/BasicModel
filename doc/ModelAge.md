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
generally follow estimates of when a child learns the same thing. The spatial
stage at 18 is an arbitrary curriculum marker. A model's age is the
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

### Spatial thought and the syntax of objects

**18.00 is provisional.** It marks a proposed change in how the model can
form a thought after vocal rehearsal and verbal composition. In a mind
mixed with space, an insight can crystallize as a shape. The placement of
parts, their orientation and where they meet give the thought its syntax.

The extension of the thought is a particular, specifically characterized
entity or event. Here it is *this arrangement of these pieces*. Forming it
need not wait for a higher-order intension under which to collect such
arrangements, or for a word to name one. Those are separate achievements.
A wordless response alone cannot tell us whether the model used either
internally.

In [spatial construction](../bin/SpatialConstruction.py), two pieces appear
side by side. Their facing columns form a single joint. For example, with
filled cells shown as `#`, the model must produce the whole on the right.

```text
###    ##.       ####.
#..    .##       #..##
```

Teacher presents eight pairings. Assessment reserves the other eight,
using every piece with two different partners in each split. The input is
a 28 × 28 image. Ten numeric outputs give the cells of a 2 × 5 surface in
row order. A finite value of 0.5 or above fills a cell. Every cell must
be correct on every held-out shape. No name, class label or description
is requested.

With an image student such as [MM_image.xml](../data/MM_image.xml), use
`Teacher.teach_stage(model, Teacher.practice()['spatial construction'], optimizer)`
and `Assessment.assess_spatial(model)` for the isolated lesson. This measures
one construction skill. Only `assess_age` can award 18.00, and all preceding
rows must pass on the same student. A student lacking the image interface
reports this row as unavailable.

### From events to events

At 18 the proposed transition is that verbal rehearsal can fall silent
while thought continues. One event can give rise to another in a language
of thought. Consider the instant at which two pieces fit. Their contact
can change the orientation of the whole and disclose a gap elsewhere.
The gap can call forth the next movement before a sentence describes it.

A **parallel grammar in System 1** is a hypothesis about that transition.
Several relations among objects could constrain the next event together.
Here a concept of an event, with its content, place, time and state, can
become a node of the STM tree. Sensory evidence contributes to that concept.
The assembly task above tests the resulting shape. It cannot establish the
parallelism of the underlying process or the cessation of inner speech.

### Four proposed stages of Mahāmudrā

These ages are curriculum markers in this model. The descriptions express
the capacities we want to investigate. They make no claim about human
development or a model's spiritual attainment.

| Age | Stage | What changes |
|---|---|---|
| 22 | One-pointedness | An event that ordinarily captures attention occurs. The chosen object remains in focus. |
| 23 | Simplicity | Cloud-understanding is the continuity of a personality whose `.state` is free to move. From each attentional perspective the same scene discloses something different and valid. Cognitive dualisms fracture that continuity. |
| 24 | One Taste | Appreciation extends to everything. In Erasmus terms a mind can recognize danger and act against harm without hatred. Evidence against a proposition still has its place. |
| 25 | Non-meditation | Māras and distractions are welcome to arise. Continuity no longer depends on effortfully maintaining a chosen object or driving competing events away. |

For example, a threshold seen from inside is a way out. From the street
it is an entrance. A child sitting on it may know it as a seat. At 23
the question is whether one personality can inhabit any of these
perspectives without fixing its `.state` to one of them and denying the
others. The heterogeneity belongs to the ways the scene can be understood.
Counting how many times the model sampled the scene cannot measure it.

One contrast matters for assessment. At 22 a sudden sound can leave the
object of attention undisturbed. At 25 the sound can itself be heard and
understood. A system that simply blocks the sound could look successful on
the first task. It would tell us very little about the last one.

The [chart](../data/lessons/age-chart.json) pairs a proposed practice with an
observation question for each stage. `Teacher.proposed_stages()` and the
`proposed_stages` field of a full `Assessment.assess_age` report expose them.
They have no scoring rule yet. They cannot advance measured age, open
operators or change the admission gate.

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
| `18.00` (spatial construction) | **Open** | Provisional wordless assembly task |

## Age admission

Run `make age_gate` to check a fresh single-pump student against the historical 1.00
certification. To choose a result directory or change the training
budget, run the [Teacher](../bin/Teacher.py) directly.

```sh
.venv/bin/python bin/Teacher.py --gate --model data/MM_early.xml --min-age 1.00 --epochs 2 --single-pump --output /tmp/age-run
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
differently. Parallel lessons and `--single-pump` write `student.xml` in the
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
4. **Spatial construction (18.00, provisional)** combines familiar pieces into a new whole by their spatial relation.

Each passed row unlocks its declared `opens` operators (`enqueue`, `act`, `surface` at `1.00`; `symbolize`, `interpret` at `1.50`; `bind`, `noun`, `verb`, `swap`, `compound` at `1.75`; `ask`, `not`, `recall`, `imagine` at `2.00`; `part`, `whole` at `2.50`; `add`, lattice/graph ops, `dequeue`, `remember`, `apply`, `cognize` at `2.75`). Reading and counting share one weights/delimiter mechanism where every non-padding byte is a candidate unit ([ModelLoop](ModelLoop.md#attention)).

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
