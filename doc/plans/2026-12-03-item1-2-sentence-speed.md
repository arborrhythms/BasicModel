# Twenty sentences a second (item 1.2)

The goal is training at 20 sentences per second on the Apple M4 Max (32-core GPU, 36 GB).
Today it is about 2. The arithmetic is not what limits it. The work per word is about that
of a depth-4 NanoChat, about 40M parameters touched ([FutureWork](../FutureWork.md#throughput-levers-for-the-serial-loop)),
and the GPU could do that hundreds of times a second. The time goes to host code: Python
loops, and tensors read back to the host in the middle of a sentence. On Metal, each such
read waits for the GPU to finish. To be completed by Gemini.

## 1. What the code does today (read 2026-12-03)

**A sentence does not compile as one graph.** There are about 830 `.tolist()` and `.item()`
sites in `bin/`; the busiest files are `Layers.py`, `Models.py`, `Spaces.py`, `Language.py`
and `Memory.py`. That counts sites in the code, not reads made while running. Two places
are known to break a sentence's graph:

- `ConceptualSpace._bind_attended_concepts` (`bin/Spaces.py`) calls `closure()`. It uses
  the prepared `_closure_plan` only while compiling. Eager runs rebuild its lists in Python
  on each call.
- Within a batch row, the sentences packed into it are read one after another by a Python
  loop (`Models.py` near line 21744, `for sid in range(slots.shape[1])`). Each pass reads
  `bool(present.any())` on the host when not compiling. The sentences must run in order,
  since each reads what the one before it left in memory. The rows themselves (28 in
  `data/BasicModel.xml`) already run side by side in one tensor.

**A sentence's percepts are looked up once, and also elsewhere.** `FamiliarTier` calls
`ConceptualSpace.cs_lookup` once per sentence. It builds a `PerceptBank`
(`bin/BasicPercepts.py`), "the sentence's one lookup", and keeps it on the model as
`_sentence_bank` and `_sentence_banks[sid]`. `SentenceLooks` and `FragmentRead` read it per
look. `Codebook.lookup_rows` is still called from about 50 places in `bin/`: `Models.py` 11,
`BasicPercepts.py` 9, `Spaces.py` 8, `Layers.py` 6, `ModelAttention.py` 4, and others. Some of
these are in the per-word or per-look path. The perceptual space (`PartSpace`, or
`ModalSpace` when the input is demuxed) already owns `BasicPercepts`.

**Candidate paths are scored one at a time.** `bin/Models.py` near line 22351 composes the
greedy path and scores it. Then a loop over `explorePaths` (default 1, `data/model.xml`)
draws a departure and composes and scores each further path. The costs are stacked only
afterwards. `bin/WholePaths.py` near line 581 has the same loop for the output walk. Three
things keep the paths apart:

- each path's state is saved and restored between paths (`WalkTrials.ThoughtTrialState`);
- the running path is held as single records on the model (`_sentence_departure`,
  `_sentence_cost_registry`, `_compose_forced_slots`, `_attention_words`);
- decisions about a path are read on the host, for example `bool((...).any())` near line
  22359.

The save and restore exist because a path changes structures that the next path also
reads.

**The optimizer steps once per sentence, inside a shared forward.** `_sentence_train_step`
(`Models.py` near line 20529) runs a backward and an optimizer step for each sentence. The
packed sentences of a brick share one perception forward. So the sentences after the first
are differentiated through a forward whose weights the optimizer has since changed. To keep
those backwards correct, `SentenceCompose.saved_sentence_values` (`bin/SentenceCompose.py`)
holds a frozen copy of each parameter and buffer, one per version, whenever packed sentences
train (`Models.py` near line 14873). A second hook, near `Models.py` line 5981, clones every
tensor saved while the chooser's thought logits are computed. Neither hook is for
debugging. Their cost has not been measured.

**A row has no single unit.** A row holds text and, where it has one, an image, each sized
by its own setting:

| What | Its unit | Capacity | Setting |
| --- | --- | --- | --- |
| Text | a unit of the learned cut: a word, a space or a mark | 256 per row | `serialWordCapacity` |
| Text, underneath | bytes | 8,192 per row; 64 per word | `InputSpace.nOutput`, `wordSurfaceCapacity` |
| Intensity | a pixel of the row's image, or the one value beside the words | the declared box, plus 1 | `sceneShape` |

The image is not on the column axis. It is read once at the sentence's opening, beside the
text, and joined with it before the order-zero read (`ImagePercepts.read`). Looks are
counted apart, 32 per sentence (`attentionBudget`). In the math corpus (5,918 sentences) a
sentence is 10 units at the median and 11 at most, 21 to 31 bytes, so a row of 256 units is
about 25 times wider than a sentence.

**Rows hold several sentences.** With `packSentences` true, each row is filled with
consecutive whole sentences of its stream, up to 256 units. The first sentence of every row
is read together, then the second of every row, and so on, so the later passes hold only
the rows that still have a sentence. A row's stream continues into the next brick with a
soft reset. Sentences are never split, and nothing saves a part-read sentence: its percepts,
field and looks are built from the whole sentence at once.

## 2. Alec's rulings (2026-12-03)

On scoring the candidate paths as one batch: "my guess is that the different paths caused
mid-sentence changes to the data structures that both were using, which should be limited
to change only between sentences. So let's ensure that, and then run the explore/exploit
rounds in parallel."

On batching across sentences: "we are working on sentence compilation on gpu without
breaks, that's the immediate requirement".

On looking up percepts once: "we definitely need to make this change. Percepts should be
looked up once and stored in the perceptual space for the entire sentence, if that
continues to fit well with the architecture". (It fits. The perceptual space owns
`BasicPercepts`, whose read the bank is. The bank is kept on the model today.)

On the hooks on saved tensors: "we can eliminate this by combining optimizer steps. Let's
discuss." (Settled below: one sentence per row, and the hook goes.)

On Python in the traced reading loop: "schedule it". (It is step 1 below. It moves here from
item 1.3.)

On running reconstruction less often: "The cost of reconstruction is probably minimal, and
it's pretty important, so let's not do this." Reconstruction runs on every sentence.

On the batch: "We can set the batch based on memory size. that setting should be
determined at runtime, based on an approximation of the memory footprint."

On combining the optimizer steps: "For explore/exploit, we should have a single sentence
running both on the GPU at once. they should share a single input-percepts step on the GPU."
And: "For batch processing, conceptually: every batch is a row. We used to have multiple
sentences over columns, because we aligned e.g. two short sentences on one batch (stream)
with a long sentence in another batch (stream). But that happened when words were processed
one at a time, and that is not possible with the current architecture, so we probably want
just one sentence per row (the penalty there being that short sentences will have to wait
for long sentences: I don't see a way around that, unless we can save partial sentence
state across batches, in which case we fill the brick of computation except for the last
sentences of the round where the brick becomes ragged again)." Settled: one sentence per
row. The optimizer then steps once per brick, which is once per sentence position, and no
weight changes inside a forward. A part-read sentence is not saved across bricks; the
padding to the longest sentence is accepted.

On a sentence no longer being read by weights that an earlier sentence of its brick has
just taught: "is OK because weights change slowly, as long as the memories (STM/MTM/LTM)
have updated between sentences/images (columns, which are now time updates)." Settled: the
weights may wait for the brick's end; the memories may not. My reading, marked as mine: with
one sentence per row, a row's successive sentences or images are its steps in time, one to
a brick, and STM, MTM and LTM are updated at each step, before the row's next one is read.

On the columns of the brick: "you mention 256 'units'. That used to correspond to words, but
now we have intensity coupled with sentences in some cases, so lets explore what that is and
should be." I gave three options: one occurrence of any modality; text units with the image
beside them, as now; input places, bytes and pixels. His words: "Yes, occurrences". Settled:
a column of the brick is one occurrence, a percept at a place, of a word unit or of a pixel
alike.

## 3. The steps

0. **Measure first.** Take a profile of training on the math corpus with
   `data/BasicModel.xml`, on the MPS device, with the torch profiler (CPU and MPS activity)
   and `cProfile`. Train long enough that compilation is past. Record:
   - sentences per second (the "Packed training throughput" line);
   - per sentence: Python calls, calls into torch, host reads (`.tolist()`, `.item()`,
     `bool` and `int` of a tensor), and graph breaks (`TORCH_LOGS=graph_breaks`);
   - the share of time in each of: path scoring, the read, the optimizer step, the close,
     reconstruction, and the two hooks.

   Write it as `doc/benchmarks/2026-12-03-sentence-speed-baseline.md`. Each later step ends
   with the same measurement and adds a row to its table.

1. **A whole sentence on the GPU, without breaks.** This is the immediate requirement.
   - No host read inside a sentence. Go through the reads the profile finds, largest count
     first. A decision stays on the device as a mask or an index, and computation runs for
     all rows with the mask applied. A value the host truly needs is read once, at the
     sentence's end. Where a read only skips work for an empty row
     (`if not bool(x.any()): continue`), drop the skip and let the masked work run.
   - No Python in the traced reading loop. Prepare `_closure_plan` whenever a compile backend
     is set, and let `closure()` use it in eager runs too, so there is one path. A patch that
     prepared the plan whenever a backend is set was tried once and set aside (27 lines in
     `bin/Models.py`); read why before writing it again. Then
     `test_basicmodel::test_xor_weights_change_after_one_epoch` and
     `test_objective_ownership` pass.
   Done when a sentence's forward and backward compile with no graph break and no host read
   between its first byte and its end.

2. **Percepts once, in the perceptual space.** The bank is built once per sentence, as now.
   The perceptual space holds it for the whole sentence, in place of `_sentence_bank` and
   `_sentence_banks` on the model, and lets it go at the sentence's end. Each `lookup_rows`
   call the profile shows inside a sentence reads the bank instead. A row that is not in the
   bank is a defect to report, not a reason to fall back to a lookup.

3. **Paths: shared structures change only between sentences, then the paths in parallel.**
   - First, list every write a path makes during a sentence to a structure that another path
     reads. Start from what `ThoughtTrialState` saves and restores, and from the four single
     records in §1. Each such write becomes a write to that path's own rows. The structures
     that all paths share change only between sentences, when the winner is committed.
     When this holds, `ThoughtTrialState`'s save and restore go away for this loop.
   - Then the greedy path and the `explorePaths` departures run as rows of the batch, as the
     [item 1.5 design](2026-11-14-item1-5.md#the-explore-paths-as-rows-of-the-batch-alec-2026-11-19)
     describes. The opening and the greedy prefix are computed once and shared, and only the
     winner's rows are committed. Do the same for `WholePaths`.

4. **One sentence per row.** A row of the brick holds one sentence of its stream, and the next
   brick takes the stream's next sentence. Remove what several sentences in a row needed:
   - `packSentences` and the packed cursor's filling of a row with several sentences;
   - the loop over sentence positions (`Models.py` near line 21744) and the per-position
     masks (`_packed_sentence_slot_mask`, `_packed_sentence_ids` and their kin);
   - `SentenceCompose.saved_sentence_values`, since the optimizer now steps once per brick
     and no weight changes inside a forward.

   A row's memory carries from its sentence in one brick to its sentence in the next, as it
   carried between the sentences of a row. STM, MTM and LTM are updated at the end of every
   brick, before the next is read (§2). Show it with a test: a row whose second sentence
   refers to its first reads the first from memory when the two are in successive bricks. Read the second hook, on the chooser's thought
   logits (`Models.py` near line 5981), and say whether anything still changes a tensor it
   guards; remove it if nothing does. This step changes training results: a sentence is no
   longer read by weights that an earlier sentence of the same brick has just taught.
   [Architecture](../Architecture.md#training-loop) keeps "stepped once per sentence".

5. **A column is one occurrence.** The width of a brick is the number of occurrences in its
   longest row: the sentence's percepts at their places, of word units and of pixels alike.
   - The image's occurrences join the sentence's bank, in place of a separate image bank
     read beside it (`ImagePercepts.image_bank`, `joined`). This is the bank that step 2
     puts in the perceptual space, and the one bank of every occurrence that item 1.3's one
     path of attention reads; build it once, with whichever item comes first.
   - One capacity, in occurrences per sentence, takes the place of `serialWordCapacity` as
     the bound on a row. It is a power of two in `data/model.xml` and `data/model.xsd`; a
     sentence with more is refused, as an overlong one is today.
   - A brick is as wide as its longest row at runtime, not as wide as the capacity.

6. **The batch from the memory footprint, at runtime.** Before training, estimate the bytes a
   batch needs:
   - a fixed part: the parameters, the optimizer state and the preallocated stores;
   - a part per row and per occurrence: what one row's sentence holds, forward and backward,
     at the brick's width.

   Take the per-row part from a short measured brick at two batch sizes, rather than from a
   formula that would need upkeep. Then choose the largest batch whose estimate fits within
   a share of the device's memory. The share is a new setting in `data/model.xml` and
   `data/model.xsd`, a power of two such as 1/2. `batchSize` stops being a hand-set number
   and is reported in the "Packed training throughput" line. A run under the test runner
   takes its share of the runner's memory cap, not of the whole device.

## 4. Rules

- One change at a time, each followed by the step 0 measurement and the targeted tests of
  the files it touches. Training results equal the current path's, to float tolerance, on a
  fixed corpus and seed. Step 4 changes results by design: compare it by the loss and the
  reconstruction error after the same number of sentences, and report both runs. Report a
  difference with its cause; do not adjust the test.
- No skip, no xfail, no seed pinning, no loosened tolerance.
- No second code path and no setting that chooses between the old way and the new. The old
  way is removed in the same change.
- Every new default goes in `data/model.xml` and `data/model.xsd`. A constant set by hand is
  a power of two.
- Reconstruction runs on every sentence (§2).
- Item 1.2 is built before item 1.3. Do not rework code that item 1.3 removes: a host read
  inside a function that [the Sigma4 spec](2026-12-02-item1-3-sigma4.md) lists for removal
  (its section 5, step 1) is left as it is, unless the step 0 profile shows it among the
  largest costs of a sentence.
- Docs describe what exists, in plain terms, with no history.
- Commit locally after each step, with a clear message. Do not push.
- The complete `make test` runs once, at the end. Do not change `bin/`, `test/` or `data/`
  while it runs.

## 5. Open with Alec

Nothing is open. Saving a part-read sentence across bricks, so that a brick is filled
except at a round's end, is not in this plan; it is a build of its own if the padding proves
costly.

## 6. Text for the implementer

~~~
Twenty sentences a second (item 1.2; doc/plans/2026-12-03-item1-2-sentence-speed.md).

Read sections 1 to 4 of that plan first. Goal: training at 20 sentences per second on this
M4 Max with data/BasicModel.xml on the math corpus, from about 2 today, with the same
results. The time goes to host code, not arithmetic.

Step 0: measure, and write doc/benchmarks/2026-12-03-sentence-speed-baseline.md (sentences
per second; per sentence the Python calls, torch calls, host reads and graph breaks; the
share of time in path scoring, the read, the optimizer step, the close, reconstruction and
the saved-tensor hooks). Repeat the measurement after every step and add its row.

Then, one at a time, each committed locally with its targeted tests passing:
1. a whole sentence on the GPU without breaks (the immediate requirement): no host read
   inside a sentence, decisions kept on the device as masks; _closure_plan prepared whenever
   a backend is set and used in eager runs too;
2. the sentence's PerceptBank held by the perceptual space for the whole sentence, and every
   lookup_rows inside a sentence reading it;
3. every write a path makes during a sentence to a shared structure moved to that path's own
   rows, so that shared structures change only between sentences; then the greedy and
   explore paths run in parallel as rows of the batch, per doc/plans/2026-11-14-item1-5.md
   "The explore paths as rows of the batch";
4. one sentence per row: packSentences, the loop over sentence positions and
   saved_sentence_values removed, the optimizer stepping once per brick;
5. a column of the brick is one occurrence of any modality: the image's occurrences in the
   sentence's bank, one capacity in occurrences, the brick as wide as its longest row;
6. the batch chosen at runtime from an estimate of the memory footprint, within a share of
   memory set in data/model.xml.

Do not run reconstruction less often. No skip, xfail, seed pinning or loosened tolerance.
No second code path or switch. Defaults in data/model.xml and data/model.xsd, powers of two.
Leave host reads in functions that doc/plans/2026-12-02-item1-3-sigma4.md removes, unless
the profile shows them among the largest costs.
Do not push. Questions on design go to Alec with options.
~~~
