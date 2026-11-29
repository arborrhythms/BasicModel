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
  `bin/FamiliarTier.py`, `bin/SentenceLooks.py`, `bin/FragmentRead.py`, `bin/Meronomy.py`,
  `bin/WordSurfaces.py`, `data/model.xml`, `data/model.xsd`. Where your work needs a change in
  one of them, write what is needed in section 8 of this document and go on; it is folded into
  an item 1.4 pass.
- **Do not wait on a question.** Take the reading nearest Alec's quoted words, build it, record
  the choice in section 8, and go on. A choice of design is his: say what you chose and what
  the other choice was.
- **The standing rules of `todo.md` hold**: no seed pinned so that a test passes, no skip or
  expected failure added, no tolerance loosened; constants set by hand are powers of two; no
  legacy path kept beside a new one; commit locally, do not push; the superproject's pointer
  is Alec's.
- **Tests.** Run the tests of what you change, not the whole suite. The corpus tests are
  model-free and quick: `test/test_felt_corpus.py`, `test/test_math_corpus.py`,
  `test/test_lesson_stages.py`, `test/test_game_corpus.py`, `test/test_training_corpus.py`.
  Heavy runs go to the second machine if this one is busy.
- **What you write is recorded** in section 9 of this document as it is built: what exists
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

So the corpus is what teaches the cut. That is the first requirement below.

## 4. What is to be built

**4.1 A stage that teaches the cut, before A1.** Rows in this order, each stage a document of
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

**4.2 The felt corpus joins the staged corpus.** Today it is in no loader and no manifest:
`training_corpus.units()` reads the lessons, the games and the math only, so the test that the
stages share no held-out row does not cover it. Give it its loader (`Data.load` has no key
for it) and its place among the stages, between A2 and A3 unless you find a reason for
another, and its entry in `data/training-corpus.json` with the same checks as the rest. Its
rows need a model with `inputIntensity` 1 and a `sceneShape`; say which stage models that
changes.

**4.3 Training reads the frozen math rows.** `loadMathChain` builds a live `MathChainCorpus`,
so what is trained on is not what is frozen and hashed. Training on the math stage reads
`data/math`, and the test that the hashes hold is then a test of what is trained.

**4.4 Mathematics in two modalities.** The math rows are text alone. Add rows in which a
number is also felt: a count beside a scene that holds that many things (the felt corpus
asks counting in words already, the item 1.6 plan §26 and §27), a number word beside its
`scalar`, and a sum beside the two scenes it joins. Graded as the text rows are, frozen under
the same manifest, with held-out pairs absent from training as `test/test_math_corpus.py`
checks for the text rows. What a model answers in intensity waits on item 1.4 (the item 1.6
plan, §44.4); build the rows and their checks, not the answering.

**4.5 No rule about characters in the corpus tools.** These cut or count by letters or by
whitespace, and reading no longer does: `lesson_stages.py:63` (`[A-Za-z]+`),
`felt_world_corpus.py:2172` (`[a-z]+`) and `:2206` (`.split()`), `study_corpus.py:52` to `:71`
(`\w+`), `game_corpus.py:22`, `prepare_corpus.py:88` (`isalpha`), `Corpus.py:78`
(`unit_capacity_bound`, which assumes a run of letters is never cut) and `:177`,
`data.py:1721` to `:1731` (`max_sentence_words`, a clip by `.split()`). Where a tool needs the
units of a row, it asks the model's own cut, as `bin/corpus_audit.py` does; where it only
bounds a capacity, it bounds by bytes. A vocabulary declared for a corpus is a list the
generator made, not a pattern matched against its text. List each place changed.

**4.6 One command each.** There is no `make` target for a corpus. Add `make corpus` (freeze
every corpus from its seed and recipes) and `make corpus_audit` (the model-free corpus tests),
so that the manifest of the full run is made and checked by two commands.

## 5. What is not in this item

- The percept code and the reading of a scene or a value (`NumericPercepts`, `ScalarPercepts`,
  `ImagePercepts`): item 1.6 landed them and item 1.4 is changing how they are read.
- What the item 1.6 plan lists as not built in §44.4 and that waits on item 1.4: a name formed
  by MTM, words for relations of place and the questions of category 14, an image given in
  answer to words, an image carried across sentences, the song.
- The four tests marked as expected failures in `test/test_item16_naming.py` and the four in
  `test/test_math_chain.py`: they are there today. Add none. Say in section 9 whether your work
  changes any of them.

## 6. Found on the way, to be put right here or reported

- The vocabulary of the felt corpus is 87 in the item 1.6 plan §15.1 and 89 in
  `data/felt/manifest.json`: find which is right.
- The item 0.5 spec names `test_math_corpus_frozen.py` and `test_training_corpus_manifest.py`;
  the built files are `test/test_math_corpus.py` and `test/test_training_corpus.py`. And its
  source for A1 is `data/corpus-lessons.json` where the code reads
  `data/lessons/parts-of-speech.json`. Say which stands.
- The comment in `data/model.xml` on the dataset keys lists `tomatoes`, which `Data.load` does
  not have, and omits most that it has. That file is not yours: report the right list in
  section 8.

## 7. Done when

- The staged corpus has the cut's stage first, the felt corpus in its place, and the two
  modalities of mathematics, all frozen under `data/training-corpus.json`, made by `make
  corpus` and checked by `make corpus_audit`.
- Training on the math stage reads the frozen rows.
- No corpus tool cuts or counts text by a rule about characters.
- On the branch `item1-4-learned-cut`, a model with nothing learned, given the cut's stage,
  cuts a held-out sentence of A2 and a held-out row of A3 into their words, numbers and
  delimiters; the rows each delimiter needed are reported.
- Section 9 says what exists.

## 8. Needed from item 1.4, and choices made (the builder writes here)

## 9. What exists (the builder writes here)
