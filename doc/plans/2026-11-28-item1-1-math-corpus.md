# Item 1.1: more work on the synthetic and multimodal math corpus

A brief for the builder of item 1.1 (Claude, 2026-11-28). Item 1.1 is in `todo.md`: Alec,
2026-11-28, "Three major items need attention before a complete run: 1.3
doc/extend_proposal.md; 1.2 more compilation and optimization work; 1.1 more work on the
synthetic/multimodal math corpus". It is built beside item 1.4, which another builder holds.

Item 1.6, which made the felt world and the second modality, is done and integrated; its
design is in [the item 1.6 plan](2026-11-18-item1-6-felt-math-world.md). This item builds on
it. Where this brief names a section of another document, read that section; nothing here
replaces it.

## 1. How to work

- **Your own worktree and branch, cut from `main`.** Not the branch `item1-4-learned-cut`,
  which changes how every sentence is read and is not yet merged.
- **Files you do not change**, because item 1.4 changes them at every pass: `bin/BasicPercepts.py`,
  `bin/Spaces.py`, `bin/Layers.py`, `bin/Language.py`, `bin/Models.py`, `bin/Salience.py`,
  `bin/FamiliarTier.py`, `bin/SentenceAttends.py`, `bin/FragmentRead.py`, `bin/Meronomy.py`,
  `bin/WordSurfaces.py`, `data/model.xml`, `data/model.xsd`. Where your work needs a change in
  one of them, write what is needed in section 9 of this document and go on; it is folded into
  an item 1.4 pass.
- **One stop, and only one.** The audit and its proposal (section 4) go to Alec before anything
  in the proposal is built. Outside that:
- **Do not wait on a question.** Take the reading nearest Alec's quoted words, build it, record
  the choice in section 9, and go on. A choice of design is his: say what you chose and what
  the other choice was.
- **The standing rules of `todo.md` hold**: no seed pinned so that a test passes, no skip or
  expected failure added, no tolerance loosened; constants set by hand are powers of two; no
  legacy path kept beside a new one; commit locally, do not push; the superproject's pointer
  is Alec's.
- **Tests.** Run the tests of what you change, not the whole suite. The corpus tests are
  model-free and quick: `test/test_felt_corpus.py`, `test/test_math_corpus.py`,
  `test/test_lesson_stages.py`, `test/test_game_corpus.py`, `test/test_training_corpus.py`.
  Heavy runs go to the second machine if this one is busy.
- **What you write is recorded** in section 10 of this document as it is built: what exists
  now, with the command that made it and the test that checks it. No history, no narrative.

## 2. What exists on `main` (surveyed at `6636b3e048`; verify before relying on it)

| Corpus | Generator | Frozen at | Read by |
|---|---|---|---|
| The felt world: 27 categories, 5,760 rows of `text` and `scene` | `bin/felt_world_corpus.py` (`Generator`, `verify`, `freeze`, `load`, `rows`) | `data/felt/category-NN-<name>.jsonl`, `data/felt/manifest.json` | tests only |
| The math chain: grades 00 to 08 | `bin/math_chain_corpus.py` (`MathChainCorpus`, `graded`, `freeze`, `flatten`) | `data/math/grade-00..08.jsonl`, `data/math/manifest.json` | tests and the stage tools; training generates its own rows live (`data.py` `loadMathChain`) |
| The lessons: ten phases | `bin/lesson_stages.py` (`PHASES`, `freeze`) | `data/lessons/parts-of-speech.json` | `bin/training_corpus.py` |
| The games | `bin/game_corpus.py` | `data/games/` | `bin/training_corpus.py` |
| The staged training corpus | `bin/training_corpus.py` (`units`, `freeze`) | `data/training-corpus.json` | `test/test_training_corpus.py`, `bin/stage_models.py` |

The stages, in order ([Training](../Training.md#the-staged-training-corpus);
`training_corpus.py`): A1 words only (lessons `words`, `interpret`); A2 simple sentences and
synthetics (lessons `clause` to `relations`, and the games); A3 math (`data/math`); then B1,
B2, B3, which start on Alec's word after he has read A3's operator table.

A row may carry more than text. `InputSpace.prepInput` takes `dict(text=, scalar=, scene=)`:
`scalar` is one number felt beside the words, `scene` is `[[x, y, z, steps], ...]` in the box
`architecture.sceneShape`. A model reads them only with `inputIntensity` 1
([the item 1.6 plan](2026-11-18-item1-6-felt-math-world.md), §25, §30 to §33). The felt rows
carry `text` and `scene`. The math rows carry text alone.

The commands that freeze, each run from the repository's root:

```bash
PYTHONPATH=bin .venv/bin/python bin/felt_world_corpus.py freeze --seed 20261118 --recipes data/felt/recipes --out data/felt
```

```bash
PYTHONPATH=bin .venv/bin/python bin/math_chain_corpus.py freeze --seed 20261112 --out data/math
```

```bash
PYTHONPATH=bin .venv/bin/python bin/training_corpus.py freeze --root . --local-root .
```

## 3. What item 1.4 changes for a corpus

Reading no longer cuts text by a rule. Alec, 2026-11-28: "There should not be a lexer: just
properties and parts over all ascii characters... so of course non-letters would be admitted
until selected against by attention", and "The less A Priori the better."
([the item 1.4 plan](2026-11-23-item1-4-verbs-in-the-field.md), §9.17.5.12 and §9.17.5.13.)

- A model that has learned nothing reads a row of text as **one unit**.
- The cut is learned by recurrence: a byte comes to stand as a unit of its own, a
  *delimiter*, when that makes the units between recur. A word alone is one unit from its
  first reading. Rows of two words teach the space. Measured on the branch: single words, no
  cut; rows of two words, the space learned; a comma is learned as a delimiter after about 188
  rows that hold the same words with and without it.
- A delimiter is read and said again, and is no word.
- Alec, on the comma: "it looks like we learn it eventually, so lets just have a good training
  corpus." And of the three problems of a model that reads bytes: "The three problems may not
  be problems if single-word learning is learned first."

So the corpus is what teaches the cut. That is the first of the gaps already seen (section 5).

## 4. First: the audit, and the proposal of gaps

Alec, 2026-11-28, on what this item is: "audit what exists against what the full run needs and
propose the gaps, especially as it relates to the assessment tool and its ability to pre-train
a model to increase its mental age."

**The assessment.** A model has an *age*, in years, and the assessment is its only reader and
writer ([Glossary](../Glossary.md), "The assessment"). The chart of what must be learned to
qualify an age is [ModelAge](../ModelAge.md): its rows run from before words (0.70, object
permanence) through single words (1.00, a word said back), words together (1.75, two words
taken in order and said back), counting (3.00 and on) to forms and logic (6.00, exclusive or),
and the age is the first row not passed, not the best result. The code: `bin/Assessment.py`
(`read_sentence`, `assess_age`, `qualification`, `checkpoint_qualification`, `at_age`,
`begin_echo_lesson`), `bin/AgeChart.py` (`chart`, `measured_rows`, `echo_lesson`),
`bin/AssessmentProbe.py`, the known probe `data/assessment/known_probe.json`, and the mark
`requires_mental_age(task)` in `test/assessment_support.py`, by which a test asks that the
saved model has reached a row before it runs. `bin/stage_models.py` rehearses the stages and
saves a model after each; `bin/pretrain_reading.py` teaches reading before the rest. Metal
Baby's age, as the chart records it, is 1.00.

**What the full run needs** (`todo.md`, item 0): it "opens with three analyzable stages (words;
simple sentences and synthetics; math), a model saved after each", and the long corpus starts
only after Alec has read the operator table. A stage is left "when its measure passes, not
after a fixed number of presentations" ([ModelAge](../ModelAge.md), "How the tasks are
taught").

**The audit.** One table, a row for each row of the age chart, in the chart's order:

| Column | What it holds |
|---|---|
| Age and task | as the chart has them |
| Measured by | the function or test that decides the row from the model's answer, or "nothing" |
| Taught by | the corpus stage and file whose rows teach it, or "nothing" |
| Rows | how many rows teach it, and how many are held out for measuring it |
| Modality | text, a number felt, a scene, or more than one |
| Reached today | whether a model trained on that stage from nothing passes the row, measured, or "not run" with the reason |

And a second table the other way: each corpus (the lessons' ten phases, the games, the math
grades 00 to 08, the felt corpus's 27 categories), with the chart's row it serves, or "none".

**The gaps to look for.** A row of the chart that no corpus teaches. A row that a corpus
teaches and nothing measures. A corpus that serves no row. A row whose teaching rows and
measuring rows are not disjoint. A step from one row to the next that is too large for one
stage (the chart keeps rows with no test on purpose: "it might inform subgoals that will help
us to break down a subsequent task"). A stage that needs an age the stage before it does not
bring a model to. A row that can only be taught with a second modality that the stage's model
does not read.

**Pre-training to an age.** The question the audit answers: starting from a model with nothing
learned, which stages, in which order, bring it to each age of the chart, and where does the
ladder break? Say what exists of a procedure that trains a stage until the assessment passes
its row, saves the model with its age, and goes on to the next; what is missing for it to run
from nothing to the age the full run needs without a hand; and which age the full run needs at
its start, as far as `todo.md` item 0 and the chart say, marked as your reading where they do
not say.

**The proposal.** A list of gaps in the order the ladder needs them filled, each with what
would fill it (rows, of which kind, how many, in which stage, measured by what), its size, and
what it waits on in item 1.4. Written as section 4.1 of this document, below. It goes to Alec.
Nothing in it is built before he has answered.

### 4.1 The audit's tables and the proposal (the builder writes here)

#### From the age chart to the frozen teaching material

Baseline `17c627d4aa`. Rows follow the display order of ModelAge. The assessment itself visits the measured rows by increasing age. The teaching column names the nearest staged lesson in `data/lessons/parts-of-speech.json`. Counts there are available records for that lesson, an upper bound on relevant practice. In particular, a declarative sentence supplies reading practice but does not supply a semantic answer. “Nothing” means no dedicated staged lesson identified. The reverse inventory below includes related operator exercises and unstaged scenes.

For each measure the two numbers are executable cases and cases whose input text occurs verbatim among A1–A3 training units (including supplied targets). An input match warrants checking the context, prompt and answer. A missing input match does not establish a recipe-level holdout. The age cases have no registered independent split. Text cases use `Assessment._text_row` and exact returned answers. XOR uses `_xor_result` on four numeric pairs also used to teach the truth table.

Every “NR” means not run from a fresh stage-trained checkpoint in this audit. The checked-in rehearsal has a two-document limit, one epoch and incomplete A2 games. It cannot establish a full-stage result. Historical age 1.00 on another revision and the known probe’s internal diagnostics are separate evidence.

| Age | Task | Assessment measure | Teaching (available records) | Cases / matching input | Measure modality | Reached |
|---:|---|---|---|---:|---|---|
| 0.70 | A thing is kept when it is out of the look (object permanence). Peekaboo: a thing that goes away and comes back is one identity, made when it was first there and reactivated when it returns | one word | nothing | 2 / 0 | text | NR |
| 0.75 | A heard form is said back as a form, with no meaning asked | nothing | nothing | 0 / 0 | — | NR |
| 1.75 | A thing that is moved while out of the look is expected where it was taken (invisible displacement). Two stories with the same last question: Felix goes into a box and the box is moved; Felix leaves the box and then the box is moved | nothing | nothing | 0 / 0 | — | NR |
| 1.00 | A word is said back (the echo test) | test_echo_a_word_with_its_own_look | words (12); echo-among-words (57, outside A) | 19 / 2 | text | NR |
| 1.50 | Ten words are said back; a thing is named by one word | Felix | words (12), interpret (8) | 11 / 3 | text | NR |
| 1.70 | Twenty words are said back | twenty words | words (12) | 20 / 3 | text | NR |
| 2.00 | Fifty words are said back | nothing | words (12) | 0 / 0 | — | NR |
| 1.50 | Two words are said back in order as a sequence, with no understanding asked | nothing | nothing | 0 / 0 | — | NR |
| 1.75 | Two words are taken in order and said back as a sentence | test_echo_a_sentence_of_two_words | clause (28) | 6 / 0 | text | NR |
| 2.00 | A noun and a verb (who did what) | Felix ran | clause (28) | 2 / 0 | text | NR |
| 2.00 | A property and a thing ("fast cat") | nothing | modifiers (48) | 0 / 0 | — | NR |
| 2.25 | "What" is answered | what is cat ? | interpret (8) | 2 / 0 | text | NR |
| 2.50 | A sentence of three words is taken in order and stopped | three-word lesson sentences | clause (28) | 16 / 8 | text | NR |
| 2.50 | "in" and "on" | nothing | prepositions (60) | 0 / 0 | — | NR |
| 2.50 | Two unrelated words are said back in order | reading_two | nothing | 4 / 0 | text | NR |
| 2.50 | "Where" is answered | nothing | prepositions (60) | 0 / 0 | — | NR |
| 2.50 | More than one ("cats") | nothing | nothing | 0 / 0 | — | NR |
| 2.75 | A thing is named in a sentence with "is" | This is Felix. | interpret (8) | 2 / 1 | text | NR |
| 2.75 | A relation of place in a sentence | cat is on mat | prepositions (60) | 2 / 0 | text | NR |
| 3.00 | A determiner | the cat ran | determiners (32) | 2 / 0 | text | NR |
| 3.00 | A sentence of four words is taken in order and stopped | four-word lesson sentences | modifiers (48) | 4 / 4 | text | NR |
| 3.00 | "Who" is answered | what sleeps ? | ask (16) | 2 / 0 | text | NR |
| 3.25 | A pronoun for a third person ("he") | he ran | nothing | 2 / 0 | text | NR |
| 3.25 | A determiner, an adjective, a noun and a verb | the fast cat ran | modifiers (48) | 2 / 0 | text | NR |
| 3.50 | Three unrelated words are said back in order | nothing | nothing | 0 / 0 | — | NR |
| 3.50 | "Why" and "how" are answered | nothing | nothing | 0 / 0 | — | NR |
| 4.00 | A sentence of five or six words is taken in order and stopped | longest sentences and held out | prepositions (60) | 8 / 1 | text | NR |
| 4.25 | An adverb | adverb | adverb (48) | 2 / 0 | text | NR |
| 4.50 | One thing is compared with another ("bigger than") | bigger than | nothing | 2 / 0 | text | NR |
| 5.00 | Four unrelated words are said back in order | reading_four | nothing | 4 / 0 | text | NR |
| 2.75 | "One" is told from more than one | nothing | nothing | 0 / 0 | — | NR |
| 3.00 | The counting words are said in order, to "4" | count to four | nothing | 16 / 8 | text | NR |
| 3.25 | "Two" and "three", each learned in turn | nothing | nothing | 0 / 0 | — | NR |
| 3.50 | Singing: a counted sequence with a number left out is said whole | nothing | nothing | 0 / 0 | — | NR |
| 3.75 | Each thing is counted once, and the last word said is how many | count every word once | nothing | 6 / 4 | text | NR |
| 4.50 | The counting words are said in order, to "10" | count to nine | nothing | 1 / 0 | text | NR |
| 5.00 | Counting on request with nothing to count: "Please count from one to 15" | nothing | nothing | 0 / 0 | — | NR |
| 5.00 | What comes after a counting word, asked anywhere in the list | nothing | nothing | 0 / 0 | — | NR |
| 0.75 | A known word is recognised by its form, and is not seen inside a longer word that only shares its letters | recognise a form | nothing | 4 / 2 | text | NR |
| 2.25 | "Not": what is absent is told from what is present | not | nothing | 2 / 0 | text | NR |
| 3.00 | "And" and "or" over two properties | and and or | nothing | 8 / 0 | text | NR |
| 6.00 | One or the other but not both (exclusive or) | exclusive or | standalone XOR (4), outside A | 4 / 4 | numeric pair | NR |

#### From the frozen files to the chart

One record per lesson, one JSONL row elsewhere. Nontraining includes every split other than train, including transfer and beyond. A chart link denotes practice for that task, not a passing measure. Games are grouped across tiers by game name. Felt files are outside A1–A3.

| Source | Train | Nontraining | Nearest chart task |
|---|---:|---:|---|
| A1 lesson words | 12 | 3 | word echo |
| A1 lesson interpret | 8 | 2 | one-word naming |
| A2 lesson clause | 28 | 7 | noun and verb |
| A2 lesson ask | 16 | 4 | who |
| A2 lesson verb | 96 | 24 | noun and verb |
| A2 lesson modifiers | 48 | 12 | property and thing |
| A2 lesson determiners | 32 | 8 | determiner |
| A2 lesson adverb | 48 | 12 | adverb |
| A2 lesson prepositions | 60 | 15 | in/on |
| A2 lesson relations | 48 | 12 | what (identity and kind) |
| games/adverb | 177 | 143 | adverb |
| games/ask | 96 | 80 | what / who |
| games/bind | 127 | 193 | none |
| games/compound | 270 | 50 | none |
| games/compound_unary | 19 | 2 | none |
| games/conjunction | 266 | 642 | and |
| games/definite | 19 | 2 | determiner |
| games/definite_unary | 19 | 2 | determiner |
| games/disjunction | 152 | 168 | or |
| games/equal | 250 | 70 | none |
| games/generic | 91 | 77 | none |
| games/implies | 127 | 193 | none |
| games/intersection | 40 | 23 | none |
| games/lift | 114 | 62 | none |
| games/lower | 19 | 2 | none |
| games/lower_unary | 19 | 2 | none |
| games/non | 19 | 2 | not |
| games/not | 53 | 63 | not |
| games/part | 265 | 55 | none |
| games/preposition | 160 | 50 | relation of place |
| games/preposition_unary | 8 | 2 | relation of place |
| games/product | 190 | 20 | none |
| games/sum | 270 | 50 | none |
| games/surface | 16 | 5 | none |
| games/surface_unary | 16 | 5 | none |
| games/transpose | 250 | 70 | none |
| games/unary_chain | 78 | 78 | none |
| games/union | 270 | 50 | none |
| games/universal | 19 | 2 | none |
| games/verb | 228 | 92 | noun and verb |
| games/whole | 262 | 58 | none |
| math/grade-00.jsonl | 40 | 0 | successor |
| math/grade-01.jsonl | 12 | 9 | what |
| math/grade-02.jsonl | 17 | 4 | what (alias) |
| math/grade-03.jsonl | 18 | 3 | none |
| math/grade-04.jsonl | 11 | 9 | successor |
| math/grade-05.jsonl | 95 | 12 | none |
| math/grade-06.jsonl | 95 | 12 | none |
| math/grade-07.jsonl | 200 | 75 | none |
| math/grade-08.jsonl | 0 | 48 | none |
| felt/category-01-word-alone.jsonl | 100 | 60 | word echo |
| felt/category-02-naming.jsonl | 100 | 80 | one-word naming |
| felt/category-03-presence.jsonl | 100 | 100 | presence / absence |
| felt/category-04-kinds.jsonl | 100 | 100 | what |
| felt/category-05-and-or.jsonl | 100 | 100 | and / or |
| felt/category-06-order-of-levels.jsonl | 100 | 120 | none |
| felt/category-07-one-thing-clause.jsonl | 100 | 100 | noun and verb |
| felt/category-08-two-thing-clause.jsonl | 100 | 100 | noun and verb |
| felt/category-09-passive.jsonl | 100 | 100 | none |
| felt/category-10-adjective.jsonl | 100 | 100 | property and thing |
| felt/category-11-comparative-size.jsonl | 100 | 120 | bigger than |
| felt/category-12-determiners.jsonl | 100 | 80 | determiner |
| felt/category-13-adverb.jsonl | 100 | 100 | adverb |
| felt/category-14-place-of-two.jsonl | 100 | 360 | relation of place |
| felt/category-15-place-among-three.jsonl | 100 | 100 | relation of place |
| felt/category-16-motion-direction.jsonl | 100 | 100 | none |
| felt/category-17-tense.jsonl | 100 | 100 | none |
| felt/category-18-aspect.jsonl | 100 | 100 | none |
| felt/category-19-order-of-events.jsonl | 100 | 120 | none |
| felt/category-20-events-compared.jsonl | 100 | 100 | none |
| felt/category-21-later-mention.jsonl | 100 | 100 | pronoun / earlier referent |
| felt/category-22-relative-clause.jsonl | 100 | 100 | none |
| felt/category-23-two-clauses.jsonl | 100 | 100 | none |
| felt/category-24-if.jsonl | 100 | 120 | none |
| felt/category-25-kind-follows.jsonl | 100 | 120 | what |
| felt/category-26-said-mathematics.jsonl | 100 | 60 | successor (partial) |
| felt/category-27-counting.jsonl | 200 | 120 | cardinality |

36 assessment case occurrences use input text seen in A1–A3 training. For example, `Felix` is present in the training inventory. The manifest checks corpus splits, but AgeChart cases are outside that check.

#### Where the ladder breaks

The earliest executable row asks “What was there?” after Felix or Ciao. There is no staged delayed-recall lesson. A pass on word echo alone therefore cannot award age 1.00. At 0.75, the executable form test asks for silence on longer near-matches. The heard-form row has no separate measure. Later, the executable count-to-ten proxy stops at nine. Numeric XOR requires a different input/output shape from the embedding reader, so a single current reader cannot earn 6.00 through this assessment. No fresh run establishes an attained age for any of A1–A3.

The rehearsal saves M0 and MA1–MA3 and checks lesson-specific criteria. It continues after a lesson exhausts its budget. Registration independently checks the checkpoint, criteria and operator table. Reading pretraining assesses before saving, but selects on reading order. Qualification and at_age consume the assessed value. Neither runner implements an uninterrupted train-to-age progression. Item 0 specifies words, sentences, then math, with saved models and review before B. My reading is that A1 may start fresh. There is no specified numeric age for starting A or B. Do not infer one from the XOR gate.

#### Proposed order for decision

1. **Assessment and splits (small).** Inventory complete presentations as context, input, prompt and answer. Reserve generator casts or operand pairs before generation. Check exact overlap as well. Keep familiar echo words across splits deliberately and hold out presentations in new contexts. Start with 32 training and 8 held-out delayed-recall episodes and the same budget for form recognition, balanced across the two answer types. Measure the existing 0.70 and 0.75 answers. No reader edit required for the text version. A scene-based hide-and-return trial depends on cross-sentence scene memory.
2. **Pretrain to a requested age (medium).** Keep A1–A3 for the operator table and nest age lessons inside them. Assess the fresh model, teach the first unmet measured group, reassess all prior groups, save and reload on pass. Report regression or exhaustion by row. Start with the existing echo lesson and exact byte echo of words and two-word sentences, including delimiters. Leave a suggested new developmental age for cutting undecided until held-out model output distinguishes learned cutting from whole-row echo.
3. **Cut, reading and operators (medium).** Use the A vocabulary and actual delimiter inventory. Try 32 contrastive pairs per delimiter per block and 8 reserved pairs, extend by blocks until the held-out cut passes or a declared budget expires. Report presentations per delimiter on the separate 1.4 checkout. Follow with 32 teaching and 8 measure cases per missing two-word, span or sentence subgoal. Keep diagnostic subgoals outside the earned age until they have a returned-answer measure. Use begin_echo_lesson for the first operator transition. Defer later operator flags until 1.4 defines each operator’s prerequisite and inverse.
4. **Scene and number (medium).** Enable intensity and scene shape from the first felt lesson through A3 on the continuing model. Feed existing categories before A3, then start with 32 training and 8 reserved scenes per cardinality one through three. Ask for the count in words. Pair the number word with its scalar and test sums on held-out pairs of scenes. Start with 32/8 pairs per new math grade. Keep visual cardinality as a diagnostic before spoken counting pending an agreed age. Scene or scalar answers and cross-sentence scene composition depend on 1.4.
5. **Reproducible full stages (medium).** Train on the hashed math files, remove character-based clipping and vocabulary inference, and freeze/check all sources through the two requested make targets. Keep test-only grade 08 for depth transfer. Address games training and unset rehearsal thresholds before claiming a full A2/A3 exit. For the longer counting, singing, displacement and question rows, agree on the output task before budgeting runs. Start with 32/8 examples per newly approved task. Preserve the A3 review before B.

The row counts proposed here are initial budgets. Exit depends on the measure. Suggestions 1, 3, 4, 6 and 7 are included above. Suggestions 2 and 5 begin as diagnostics. Suggestion 8 extends only as far as a defined operator transition.

### 4.2 Suggestions to weigh in the audit (Claude, 2026-11-28; Alec: "your suggestions are also welcome")

None of these is decided. Each is to be confirmed or set aside in the proposal, with the
reason.

1. *One ladder, by age.* The staged corpus is ordered by where its rows came from (lessons,
   games, math). Order it by the chart instead: for each row of the chart one small stage that
   teaches it, its own held-out rows that measure it, and its exit by the assessment. A stage
   then has one question, and a break in the ladder shows as one row.
2. *Rows for what the cut teaches.* Reading from nothing now begins below the chart's first
   word: a row of text is one unit until the cut is learned. That is something learned, so it
   is rows of the chart: a row cut into its words; a delimiter read and said back. They come
   before 1.00.
3. *The echo with its delimiters.* "A word said back" (1.00) and "two words taken in order and
   said back" (1.75) do not say whether the space between is said. It is now read and said
   again, so the measure can ask for the row exactly as given.
4. *Pre-training to an age as one command.* The pieces exist (`stage_models.py`,
   `Assessment.assess_age`, `at_age`, the saved model's age) but nothing runs the loop: train
   a row's stage, assess, save the model with its age, go to the next, and stop with the name
   of the row where it cannot go on. That loop is what "pre-train a model to increase its
   mental age" needs, and it is the first thing I would build after the audit.
5. *Number by sight before number by word.* The chart puts counting at 3.00 and on, by counting
   words. A child tells one, two and three apart by sight before counting them; the felt
   corpus has scenes of a few things. A row for "how many, up to three, from a scene" before
   the counting rows would ground the first number words in the second modality, and it is the
   natural first row of mathematics in two modalities.
6. *Held-out rows by construction.* Measuring rows made from the same recipes as teaching rows
   with held-out casts, as the felt corpus does, for every stage; then disjointness is checked
   by the manifest and not by search.
7. *What was learned is measured again.* After each later stage the earlier rows are assessed
   again, and a fall in age is reported. Item 1.4 leaves the Sigma's entries free to be
   dropped when small (no entry is permanent; Alec: "We can add that as future work if
   concepts start shifting around too much"). This is the measure that would show it.
8. *An operator is switched on at the row that teaches it.* The grammar's operators have
   running flags (`rulesAvailable`), and fragments are off until switched on. The stage that
   teaches an operator and the age at which its flag comes on should be one row of the chart,
   so that the assessment, not a configuration, turns the grammar on as the model grows.

## 5. Gaps already seen

These were seen in a first survey and are not the audit. Confirm each in the audit, place it
in the proposal's order, and build it only once the proposal is answered. Two may be built
at once, since they are defects and not choices: 5.3 (training reads what is frozen) and 5.5
(no rule about characters in the corpus tools).

**5.1 A stage that teaches the cut, before A1.** Rows in this order, each stage a document of
its own in the staged corpus:

1. single words, one a row, each read at least `chunkPromotionThreshold` times (3);
2. rows of two words, the same words, so that the space between them is what recurs;
3. rows with each other delimiter the later stages use, each beside the same words without it:
   the comma, the full stop, the question mark, the newline, and the marks the math rows use
   (`+`, `=`, and the rest: take the list from the frozen rows, do not write it by hand);
4. numbers: the digits alone, then numbers of two digits, then a number beside a word.

The words are those of A1 to A3 (the lessons', the games', the math rows' and the felt
corpus's vocabularies), so that nothing later meets a word it must first learn to cut. A row
is at most 64 bytes until the cut it needs has been taught (a unit longer than
`wordSurfaceCapacity` cannot be held). Report how many rows each delimiter needs before it is
learned, measured on the branch `item1-4-learned-cut` in a worktree of its own, with
`test/taught_cut.py` there as the model of how a lesson is driven; change nothing on that
branch.

**5.2 The felt corpus joins the staged corpus.** Today it is in no loader and no manifest:
`training_corpus.units()` reads the lessons, the games and the math only, so the test that the
stages share no held-out row does not cover it. Give it its loader (`Data.load` has no key
for it) and its place among the stages, between A2 and A3 unless you find a reason for
another, and its entry in `data/training-corpus.json` with the same checks as the rest. Its
rows need a model with `inputIntensity` 1 and a `sceneShape`; say which stage models that
changes.

**5.3 Training reads the frozen math rows.** `loadMathChain` builds a live `MathChainCorpus`,
so what is trained on is not what is frozen and hashed. Training on the math stage reads
`data/math`, and the test that the hashes hold is then a test of what is trained.

**5.4 Mathematics in two modalities.** The math rows are text alone. Add rows in which a
number is also felt: a count beside a scene that holds that many things (the felt corpus
asks counting in words already, the item 1.6 plan §26 and §27), a number word beside its
`scalar`, and a sum beside the two scenes it joins. Graded as the text rows are, frozen under
the same manifest, with held-out pairs absent from training as `test/test_math_corpus.py`
checks for the text rows. What a model answers in intensity waits on item 1.4 (the item 1.6
plan, §44.4); build the rows and their checks, not the answering.

**5.5 No rule about characters in the corpus tools.** These cut or count by letters or by
whitespace, and reading no longer does: `lesson_stages.py:63` (`[A-Za-z]+`),
`felt_world_corpus.py:2172` (`[a-z]+`) and `:2206` (`.split()`), `study_corpus.py:52` to `:71`
(`\w+`), `game_corpus.py:22`, `prepare_corpus.py:88` (`isalpha`), `Corpus.py:78`
(`unit_capacity_bound`, which assumes a run of letters is never cut) and `:177`,
`data.py:1721` to `:1731` (`max_sentence_words`, a clip by `.split()`). Where a tool needs the
units of a row, it asks the model's own cut, as `bin/corpus_audit.py` does; where it only
bounds a capacity, it bounds by bytes. A vocabulary declared for a corpus is a list the
generator made, not a pattern matched against its text. List each place changed.

**5.6 One command each.** There is no `make` target for a corpus. Add `make corpus` (freeze
every corpus from its seed and recipes) and `make corpus_audit` (the model-free corpus tests),
so that the manifest of the full run is made and checked by two commands.

## 6. What is not in this item

- The percept code and the reading of a scene or a value (`NumericPercepts`, `ScalarPercepts`,
  `ImagePercepts`): item 1.6 landed them and item 1.4 is changing how they are read.
- What the item 1.6 plan lists as not built in §44.4 and that waits on item 1.4: a name formed
  by MTM, words for relations of place and the questions of category 14, an image given in
  answer to words, an image carried across sentences, the song.
- The four tests marked as expected failures in `test/test_item16_naming.py` and the four in
  `test/test_math_chain.py`: they are there today. Add none. Say in section 10 whether your work
  changes any of them.

## 7. Found on the way, to be put right here or reported

- The vocabulary of the felt corpus is 87 in the item 1.6 plan §15.1 and 89 in
  `data/felt/manifest.json`: find which is right.
- The item 0.5 spec names `test_math_corpus_frozen.py` and `test_training_corpus_manifest.py`;
  the built files are `test/test_math_corpus.py` and `test/test_training_corpus.py`. And its
  source for A1 is `data/corpus-lessons.json` where the code reads
  `data/lessons/parts-of-speech.json`. Say which stands.
- The comment in `data/model.xml` on the dataset keys lists `tomatoes`, which `Data.load` does
  not have, and omits most that it has. That file is not yours: report the right list in
  section 9.

## 8. Done when

- The audit's two tables and the proposal are in section 4.1, and Alec has answered the
  proposal.
- What he approved is built. The rest of this list was written before the audit and stands
  only as far as the proposal keeps it.

- The staged corpus has the cut's stage first, the felt corpus in its place, and the two
  modalities of mathematics, all frozen under `data/training-corpus.json`, made by `make
  corpus` and checked by `make corpus_audit`.
- Training on the math stage reads the frozen rows.
- No corpus tool cuts or counts text by a rule about characters.
- On the branch `item1-4-learned-cut`, a model with nothing learned, given the cut's stage,
  cuts a held-out sentence of A2 and a held-out row of A3 into their words, numbers and
  delimiters; the rows each delimiter needed are reported.
- Section 10 says what exists.

## 9. Needed from item 1.4, and choices made (the builder writes here)

The staged source is `data/lessons/parts-of-speech.json`. AgeChart separately derives cases from `data/corpus-lessons.json`. The implemented checks are `test/test_math_corpus.py` and `test/test_training_corpus.py`. Data.load dispatches mnist, images, xor, phrases, grammar, substitution, queries, sequences, text, curriculum, inline, math and math_chain. The shared model.xml dataset comment belongs to 1.4. The felt manifest declares 89 vocabulary entries. Use this frozen inventory for this revision.

Early recall uses two questions about the immediately preceding presentation. Each question has every name as a possible answer. For form recognition the model first sees the base form. It then receives either the base (say it back) or a longer near-match (silence). The assessment reserves the cast across both tasks. This tests recognition after exposure within an episode. Retention across a longer gap is a later task.

The separate 1.4 branch is still under development. Alec approved measuring the current reader in its place. The baseline and each later cut probe record the actual spans. A pass already present at the start receives zero contrast presentations to first pass. The course configuration keeps whitespace available, enables the native boundary learner, and uses serial buckets from 16 through 128 so complete academic sentences fit. The standalone corpus-lesson and rehearsal configurations retain their original buckets.

On the native answer path in `Models.runBatch`, the textual realization scorer receives a target for `What.supervised`. The explicit `What.past` request can retrieve the preceding presentation through `Data.what`, but its text target is excluded from that scorer. A real training checkpoint returned silence with zero answer-construction cost for the temporal requests for Ash and Bay. The corresponding supervised questions had positive costs, 0.906 and 0.976. The course supplies paired choices under supervised text scoring, then withdraws the choices. An item 1.4 change would be needed to train temporal spoken answers directly with this scorer.

## 10. What exists (the builder writes here)

Section 4.1 inventories the frozen data and executable chart at `17c627d4aa` using `AgeChart.chart()`, `training_corpus.units(Path("."))`, the lesson records and the three generator manifests. This audit changes no expected failures.

Baseline check: `PYTHONPATH=bin python -m pytest -q test/test_felt_corpus.py test/test_math_corpus.py test/test_lesson_stages.py test/test_game_corpus.py test/test_training_corpus.py` — 40 passed. The existing local part B assembly check skipped because that assembly is absent in the worktree.

### Early text lessons and training to an assessed age

`data/lessons/early-age.json` supplies 16 training names and four reserved names. Each task expands to 32 distinct teaching episodes and eight assessment episodes. `AgeChart.chart()` uses the held-out episodes for the 0.70 and 0.75 rows. The 1.00 teaching stage uses the existing echo-among-words file. The historical baseline table in section 4.1 describes the earlier chart.

From the repository root, with the project Python environment active:

```sh
MODEL_COMPILE=none python bin/pretrain_to_age.py --config data/MM_corpus_lessons.xml --target 0.75 --epochs 1 --output runs/early-age
```

Use a new output directory for each trial. The command assesses a fresh model, trains the first unmet task, and repeats the assessment from the beginning after each block. It writes the per-case answers to `report.json`. An advance produces an age-labelled checkpoint after reload and reassessment. The process exits unsuccessfully on exhaustion, regression, a missing lesson, or a reload mismatch. The epoch limit applies to each task. The 1.00 lesson opens the existing echo operators. A target above the available lessons can be requested to identify the first unmet row.

The November 22 age of 0.70 was assigned by hand from fixture results at `1f48e6c2a3`, before the model stored an age (see `git show 3888ccf382:doc/ModelAge.md`). Three of four text fixtures passed the first known-probe rung. It presents a known word three times and checks for a trusted definition and a stable object identity. The later returned-answer chart at `38c199c4de` instead asks “What was there?” after Felix or Ciao. The current recall measure retains that question and adds a second phrasing with four reserved names.

The initial item 1.1 trial used `XOR_grammar.xml`, which inherits disabled answer synthesis. A controlled fresh-model comparison gave a floating-point zero for each original and reserved case (0/2 and 0/8). Assessment decodes only returned text. The train-to-age command now reports an incompatible configuration before scoring this model. On a fresh `MM_corpus_lessons.xml` model, the same comparison returned an empty byte string on every case (0/2 and 0/8). These measurements use the same weights for the two case sets within each configuration. They do not measure the November 22 identity proxy.

```sh
PYTHONPATH=bin python -m pytest -q test/test_pretrain_to_age.py test/test_mental_age.py
```

The staged model completed one epoch of 32 recall episodes with compilation disabled. It scored 0/8 before training and 0/8 afterward, and ended at age 0.00. A separate fresh staged instance failed the three-read identity probe on both Felix and Aster: unknown word, untrusted definition and no unique object. This establishes a difference in initial vocabulary relative to the historically passing fixtures. It does not isolate which prerequisite limits recall after training.

### Training sequence and available developmental text

Train on dedicated teaching episodes. Use the assessment to identify the first unmet task, measure progress on reserved episodes and verify the saved model before advancing. Record the model configuration, task, number of teaching presentations, held-out answers and any regression. Keep the historical three-read identity probe as a diagnostic when delayed recall fails. It can distinguish failure to recognize the name from failure to recall and say it.

A failed verbal recall case leaves several possible causes. As a teaching progression, establish immediate echo of a familiar training name, then recall that same name across one presentation boundary with one fixed question, then alternate names and question wordings. Measure immediate echo separately from delayed recall at each step. Use the reserved names only for assessment. A pass on an easier teaching exercise earns no age by itself. Introducing this finer teaching sequence is distinct from changing the assessment.

After the early lessons, use the tracked A1 word lessons, A2 sentences and games, and A3 graded mathematics. Retest earlier tasks after each stage. The A2 games component, the missing age lessons and the age-driven handoff to these larger stages still require implementation. Review the A3 operator table before starting B.

The main checkout already contains the B1 developmental assembly in `data/corpus/assembly-01`. Its manifest hash matches `data/training-corpus.json`. The assembly contains 658 Wordbank vocabulary presentations ordered by age of production, 895,626 AO-CHILDES utterances grouped by the child's age, and 2,524,921 written FineWeb sentences. The split within each stage is recorded in the assembly manifest. Child age orders the source material and does not certify a model's ability. B2 is the broader NanoChat base text. Local availability means no new corpus download is required to begin the graded sequence.

### Education notebook and frozen curricula

The normal entry point is `make train`. It executes `train.ipynb`, which selects the kernel's device and invokes `bin/educate.py`. `make colab_bundle` packages the trainer and AO-CHILDES shards for a VS Code notebook running in a hosted Colab kernel. The notebook smoke option runs one scene-based training presentation and one separate assessment. Reports identify the device and give the actual answer.

`make corpus` freezes lessons, games, felt scenes, studies, math, the cut curriculum and the aggregate manifest. `make corpus_audit` verifies the frozen files. The felt dataset key returns native scene dictionaries, document addresses and separately held targets. The math_chain key reads and verifies the nine frozen grade files. The stage manifest includes the early and cut lessons at A1, felt scenes at A2, and the synthetic extensions at A3. The validation-cost union keeps complete multimodal inputs.

The cut curriculum teaches single forms for the configured promotion threshold, paired forms, punctuation contrasts, digits and numbers beside words. The trainer records the observed spans of an A2 and an A3 held-out sentence after each phase. The 1.4 comparison remains outstanding: GitHub advertised no branch named item1-4-learned-cut, the local repository has no such ref, and the documented short object fc2a403ebd is absent. The results on this checkout cannot supply presentation counts on that branch.

The trainer supplements early recall with form practice, names and a fixed question before varying the question. Each executable text measure has separate practice presentations. AO-CHILDES supplies up to 32 unique short utterances per split per yearly band, with train and assessment documents assigned by the original assembly. The course uses the ten lesson phases, game records, 27 felt categories and the nine frozen math grades. Cardinality and sums take actual scene inputs; number-word practice includes an intensity. The academic lessons cover fractions, conditional probability, equations, derivatives, definite integrals and determinants. A final passage set asks for answers about short unseen literary and expository texts. Outcomes for these tasks are recorded separately from the numeric age in the checkpoint. There is no human-normed college age on the current chart.

Corpus capacity bounds in Corpus.py and data.py count bytes. prepare_corpus.py admits source-declared Wordbank forms, lesson_stages.py takes an explicit vocabulary, felt_world_corpus.py uses the cast inventory and measures maximum bytes, game_corpus.py hashes the rendered surface, and study_corpus.py transforms declared control forms. The transfer measures do not establish that this model can read arbitrary literature. None of the existing math-chain or naming expected-failure markers changed.

The six AO-CHILDES bands are interleaved with words, interpret, clause, modifiers, prepositions and relations, respectively. The reading-age check before linear equations trains the first unmet text measure up to 5.0. The assessments above echo have dedicated separate practice presentations. The executable academic gates have no assigned human age. The cut report probes each delimiter after blocks of 32 contrast pairs (64 presentations) and records the first observed pass or null.

`make corpus_audit` passed 54 tests. The top-level `make test` entry point passed 563 WikiOracle tests with five skips and completed 50 selected BasicModel cases. The full BasicModel suite collected successfully. The Apple MPS notebook completed the cut and also ran a scene-training smoke check under the default process limit. A separately extracted Colab bundle loaded all 119 curriculum groups, passed all 136 delimiter cases, and executed a multimodal CPU training step. The hosted NVIDIA runtime has not been exercised.

### Item 1.1 acceptance on the available reader

| Check | Command or artifact | Result |
| --- | --- | --- |
| Freeze and audit A1–A3 | `make corpus`, `make corpus_audit` | The staged manifest covers the early and cut curricula, the four reading subgoals, felt scenes, frozen math, and the external vocabulary reference. The audit checks hashes, reserved layouts, worked questions, and split coverage. |
| Teach the cut on a fresh model | `BASICMODEL_DEVICE=cpu MODEL_COMPILE=none PYTHONPATH=bin .venv/bin/python bin/educate.py --cut-only` | 1,494 single-form presentations, 498 pairs with spaces, 1,088 delimiter contrasts, 100 numbers, and 100 numbers beside words. All 136 reserved delimiter cases and all three held-out A2/A3 surfaces passed after the last phase. |
| Estimate where each delimiter was acquired | `cut.json` | All 17 marks already passed on eight reserved pairs before their contrast blocks. Each then received a block of 64 rows. The numeric fraction sentence lost its exact cut after the space phase and recovered after digits. This reader still has letter-run priors. Its measurements cannot determine acquisition counts on the unfinished 1.4 reader. |
| Check education independently of chart age | `stages.json`, `milestones.json`, `final-transfer.json`, `operator-table.json` | The course records split-specific answers. A3 completion requires the final saved reader to pass the transfer checks and produce the operator table. The notebook ends at A3 for review. |
| Relate language performance to developmental text | `early/report.json`, `data/assessment/vocabulary-reference.json` | AO-CHILDES supplies six target-child age bands, with each sampled utterance confined to one band and split. Elicited naming has ten independent prompts and month-specific Wordbank production counts, separated by instrument. The assembled AO-CHILDES text contains speech directed to children. The two measures provide no validated conversion to human mental age. |

The two-form echo, three-form span, property naming and spatial question each have 32 training, eight validation and eight test episodes. Each scene cardinality from one through eight has 48 training layouts, eight validation layouts and eight test layouts. Perceptual counts, scalars and scene sums precede the nine frozen grades. The grades supply 2,385 intermediate questions in worked solutions. The trainer presents those targets at their original addresses with only the preceding context. It scores the original transfer, generalization, contrast, witness, inference, haystack and beyond splits wherever supplied. Scene-only observations without an answer carry no accuracy credit.

Each of seven academic topics has method-guided and unaided practice, reserved numeric problems and eight transfer problems in another phrasing or application. The final reading set contains original narrative and expository material plus reserved extracts from Carroll and Shelley. A reported course pass requires exact answers from the saved model. The human vocabulary reference reports observed production counts from 8–18 months and 16–36 months. A month outside either sample receives an explicit unavailable result. The chart alone writes model age.

The controlled two-name diagnostic used the ordinary staged configuration and a fresh comparison with only the echo lesson's operators active. The full grammar returned neither name in the immediate or delayed task. The restricted grammar returned both familiar names immediately after repeated exposure and after one training round. On the delayed question it returned an empty answer for both names initially and “there” for both after one round. After the second round it returned neither name immediately. No diagnostic grants an age.

The one-epoch CPU course passed the cut, practised real speech and counted scenes, and scored 0/8 on delayed recall. The historical trusted-identity check passed for the training name Ash. Asked to echo Ash, the reader returned eight copies of “Ash”. Asked what was there, it returned eight copies of “What” for both Ash and the held-out Aster. Reloading the working checkpoint for one more epoch also produced 0/8. The raw AO-CHILDES assembly contained no utterances whose speaker ID matched the designated target child, so its age bands describe the listener. The month-specific Wordbank vocabulary figures come from a separate parent-report measure.

The A1 manifest names the five cut documents in presentation order. The held-out audit covers their reserved delimiter pairs, the early name tasks, and the passage questions. After regeneration the assembly scan found 448 of 3,886 held-out-only sentences in later developmental material. A bounded review restored a real M0 checkpoint, observed committed readings of both text and a counted scene, and completed the words-stage operator evaluation. Full checkpoint reviews run at the end of A3.

In the eight-pass notebook trial, the second pass exhausted the original 1,024 slots for already promoted concept pairs during scene reinforcement. The 1.1 worktree now grows this journal while keeping the candidate and tally capacities fixed. A replay from the same saved first-pass weights completed that pass. `test/test_candidate_trial_growth.py` verifies promotion order, independent speculative copies, and reset after overflow. The historical item 1.6 expected-failure markers are unchanged.

The education configuration reserves 4,096 things at one look, matching its conceptual vector count. The former reservation of 64 was exceeded on the fifth recall pass. The first four passes’ weights restored byte for byte under the larger reservation. For eager execution, the candidate pool removes padding before comparing nominated pairs with its seats. A controlled two-episode CPU replay from that checkpoint took 11.25 seconds after this change and 50.29 seconds before it. The candidate tests compare every mutable column against the fixed-shape path through insertion, eviction and an empty set of nominations.

### Eight-pass course result on the available reader

The CPU notebook completed eight recall training passes starting from a fresh M0 and continuing from working checkpoints. It scored 0/8 on the four reserved names with two question wordings after every pass. On the eighth assessment all eight answers were empty, the chart reported 0.00, and the trainer exited with `exhausted`. The final reinforcement block scored 0/8 on the youngest AO-CHILDES validation utterances and 0/8 on named counting scenes. The final supervised choices and uncued familiar-name questions each scored 0/4. The direct native read of both Ash and Aster produced no completed sentence field and left zero fields available for recall. MA1, MA2, MA3, and the final literature transfer were unreached.

A separate CPU process verified the final checkpoint tensors byte for byte and reproduced the complete recorded age assessment, including every returned answer. The final record is `output/education/education-bw32ocql/course/early/report.json` in this worktree. The preceding runs are `education-3xolisu7` (pass 1), `education-2hbak43a` (passes 2–4) and `education-6fi20nrb` (pass 5). Passes 6–8 used `make train TRAIN_ARGS="--resume-course output/education/education-6fi20nrb/course --epochs 3"` with CPU selected. Future trials can start from the committed course configuration with `make train`. The outcome supplies no evidence for college reading attainment or a human-equivalent age.

## 11. Post-Item-1.15 reconciliation (2026-12-10)

Historical §§1–10 above document the pre-Item-1.4 corpus audit and baseline runs. They are superseded in five respects for active Item 1.1 work:

1. **Completed prerequisite items merged on `main`:** Items 1.4, 1.35, 1.3, 1.25, 1.2, and 1.15 are landed on `main` (through `11f95316e8`). The §1 file-edit freeze (`Models.py`, `Language.py`, `SentenceAttends.py`, `Spaces.py`) and the unmerged `item1-4-learned-cut` branch constraint are retired.
2. **Retired legacy machinery removed:** `CandidateGrowth` (§10, L533–535), `FragmentRead` self-targets (§1, §6), `ObjectStore`, and `CandidateTrialGrowth` are retired in favor of layer-resident candidate rows (`Layer`), `DecayingSTM` (`bin/STMWorkspace.py`), and unified refcounted `BindSymbolLinks` (`bin/TemporaryPools.py`).
3. **Curriculum-only age gating & voluntary `act()` (`MotorCortex`):** `data/lessons/age-chart.json` gates lesson curricula and prompts without masking chooser operator rows (`learnedLegality=true`), and `begin_echo_lesson` / `educate.py` / `pretrain_to_age.py` must enable live-symbol `act()` (`MotorCortex`) during echo and early recall lessons instead of running with `include_act=False`.
4. **Delayed recall scoring (`What.past`):** §9 identified that `What.past` retrieves the prior presentation via `Data.what` while its text target is excluded from `Models.runBatch`'s textual realization scorer, leaving delayed recall with zero training signal (`0/8`). Fixing `What.past` scoring in `Models.runBatch` alongside `Teacher()` / `Assessment()` repairs is part of Item 1.1.
5. **Unified `.state`, `remember()`, and single-loop complex WFF integration:** Item 1.1 integrates [ModelLoop](../ModelLoop.md#one-loop-and-complex-wffs) and [the STM spec](2026-12-09-stm-cognition-and-bind.md#where-the-code-differs-now):
   - `.state` is the two evidence lanes (sought, avoided) that attention writes on a percept at `attend()`. A percept is admitted by their sum. `remember()` neither writes `.state` nor strips it: it stores the idea as it stands.
   - Separate explore and exploit passes are replaced by one operator loop starting from open attention, reusing shared `Idea` fragments across alternative attachments or bindings, and calling `remember()` for each derived clause of one complex WFF (`S₁ AND S₂ AND S₃`) in LTM, scored for WFF validity and open-attention conceptual-field reconstruction.
   - Once the single complex-WFF loop replaces explore/exploit, tear out `SentenceFork`, `architecture.singlePassExplore`, the two-regime `composeTemperature=0` / `masked_action` departure sampling split, and cross-pass `SentenceCredit` weighting; switch single-pass training to gentler per-round sampling and score parts of `S₁ AND … AND S_K` (such as leave-one-clause-out `cover_{-k}` vs. `cover_K` against `F`, plus an empty-WFF baseline) to replicate the explore counterfactual gradient differential.
   - Extend the Item 1.1 corpus and evaluation checks with ambiguous-attachment and multi-clause cases (for example, `"I saw the man with the telescope"`, and `"Alec helped Bea"` beside `"Bea helped Alec"`), verifying that each clause keeps its own ordered operands, so that who helped whom is recovered per clause, and that a question whose answer agrees across clauses draws on all of them. No label names a reading.
6. **State attention (`architecture.openStateAttention`, on by default; Alec, 2026-12-10; built in [State attention](2026-12-10-open-state-attention.md)):** `attend()` attends to `.state` as it does to `.where` and `.when`. The request's two lanes are both learned, start equal, travel only their own routes by relative-strength `max`, and filter order-zero Σ via `min(s, x)` per lane (`[min(s₀, a), min(s₁, b)]`, matching `[1, 1]` to the open pass bit-for-bit).
   - **Resolved rule & updates.** The way-back rule, delay-pair storage (`_percept_pair_*`), `min(s, x)` filter, equal `RequestRead` lane starts, and updated [ModelLoop](../ModelLoop.md#state) and [STM spec](2026-12-09-stm-cognition-and-bind.md#state-as-the-trace-of-attention) sections are documented in [State attention](2026-12-10-open-state-attention.md). Next Item 1.1 step: [Complex WFFs and fork retirement](2026-12-10-complex-wff-and-fork-retirement.md).
7. **Attention, `look` and `act` (Alec, 2026-12-10; not built; after [Complex WFFs and fork retirement](2026-12-10-complex-wff-and-fork-retirement.md) is complete; specified in [Attention, `look` and `act`](2026-12-10-attention-look-act.md)):** The network that chooses each round's operator is named Attention, and the operator that reads the input is named `look`.
   - **Attention.** It reads the cognitive state (symbols and delayed symbols) and STM. It produces the choice of operator, and writes the values of a few neurons of its own each round as order-zero percepts (`architecture.attentionPercepts`).
   - **`look` and `act`.** Each has a network of its own that reads cognition and STM. `look` forms the whole request; `act` forms the stroke. Every other operator is a function of the choice and the state of the round.
   - **Proprioception.** Attention's percepts, and the loop's record of the last round (which operator was chosen, whether it ran, and three rows for the state of the loop), are rows of the first Π that no input feeds. They are the one thing added to the conceptual state from subjective experience. The graph uses them as it will, and all three networks read them. No state is stored on STM for Attention.
   - **The open look.** It is a `look` called with the full request, through the same code as every other look, and no open field is passed to a network as an input of its own.
   - **Removes.** The tree key, the loop context, the Place input to Attention, the open look's own path, the delimiter context, delimiter look suppression, and `architecture.separateChooser`. Today a look that lands on a delimiter leaves the field unchanged so the context was the only route by which a delimiter reached anything; delimiters must return percepts and update the field just like anything else, and are learned as percepts like any other (Alec, 2026-12-11), which will take longer to train.
   - **Open.** Nothing in the spec. Only the grammar's `Delimiter` operators and non-look uses of `state.delimiters` are listed there as not examined.
8. **No stored `order` on symbol or concept pointers (Alec, 2026-12-11; not built):** Remove `order` wherever it is stored alongside a symbol or concept pointer (`STMChunks` `orders`/`grammar_orders`, `LTM0`/`Ideas` order fields, `ReferenceContext`, `ChunkJournal`), reading a concept's order directly from its array index (`order_slice` / `_row_order`).
