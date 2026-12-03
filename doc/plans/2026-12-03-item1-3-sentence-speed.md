# Twenty sentences a second (item 1.3)

The goal is training at 20 sentences per second on the Apple M4 Max (32-core GPU, 36 GB).
Today it is about 2. The arithmetic is not what limits it. The work per word is about that
of a depth-4 NanoChat, about 40M parameters touched ([FutureWork](../FutureWork.md#throughput-levers-for-the-serial-loop)),
and the GPU could do that hundreds of times a second. The time goes to host code: Python
loops, and tensors read back to the host in the middle of a sentence. On Metal, each such
read waits for the GPU to finish. To be completed by Gemini.

## 1. What the code does today (read 2026-12-03)

**Candidate paths are scored one at a time.** `bin/Models.py` near line 22351 composes the
greedy path and scores it. Then a loop over `explorePaths` (default 1, `data/model.xml`
line 22) draws a departure and composes and scores each further path. The costs are stacked
only afterwards. `bin/WholePaths.py` near line 581 has the same loop for the output walk.
Three things keep the paths apart:

- each path's state is saved and restored between paths (`WalkTrials.ThoughtTrialState`);
- the running path is held as single records on the model (`_sentence_departure`,
  `_sentence_cost_registry`, `_compose_forced_slots`, `_attention_words`);
- decisions about a path are read on the host, for example `bool((...).any())` near line
  22359.

The design for running the paths as rows of the batch is in [the item 1.5
plan](2026-11-14-item1-5.md#the-explore-paths-as-rows-of-the-batch-alec-2026-11-19). It was
not built.

**Sentences are batched across rows, and follow each other within a row.**
`data/BasicModel.xml` sets `batchSize` 28 with `packSentences` true. Each row is a stream of
text, and the rows run side by side in one tensor. Within a row, the sentences packed into
it are read one after another by a Python loop (`Models.py` near line 21744, `for sid in
range(slots.shape[1])`). They must run in order, since a sentence reads what the one before
it left in memory. The loop itself is host code. Each pass reads `bool(present.any())` on
the host when not compiling.

**A sentence's percepts are looked up once, and also elsewhere.** `PerceptBank`
(`bin/BasicPercepts.py`) is built by `lookup()`, "the one lookup of a sentence". It is kept
per sentence in `FamiliarTier` and read per look in `SentenceLooks` and `FragmentRead`.
`Codebook.lookup_rows` is still called from 73 places in `bin/`, including
`FamiliarTier.py`, `Comprehension.py`, `FieldProjection.py` and `Interpret.py`. Some of these
are in the per-word or per-look path.

**The hooks on saved tensors are needed for correctness.** `SentenceCompose.saved_sentence_values`
(`bin/SentenceCompose.py`) is on whenever packed sentences train (`Models.py` near line
14873). Packed sentences share one perception forward across several optimizer steps, one
per sentence. Each backward must read the parameters as they were in that forward, so the
hook keeps one frozen copy per parameter version. A second hook, near `Models.py` line 5981,
clones every tensor saved while the chooser's thought logits are computed, for the same
reason within a thought. Neither is for debugging. Their cost has not been measured.

**Python in the traced reading loop has not moved since 2026-11-27.**
`ConceptualSpace._bind_attended_concepts` (`bin/Spaces.py`) still calls `closure()`. It uses
the prepared `_closure_plan` only while compiling; eager runs rebuild its lists in Python
each call. `SymbolicSigma` no longer exists in `bin/`, so the `bind` half of that 1.3 line is
gone. There are about 830 `.tolist()` and `.item()` sites in `bin/`. The busiest files are
`Layers.py`, `Models.py`, `Spaces.py`, `Language.py` and `Memory.py`. That counts sites in
the code, not reads made while running.

## 2. Alec's rulings (2026-12-03)

On scoring the candidate paths as one batch: "Why are we not doing this?" (§1 gives the
reasons. They are bookkeeping, not principle, so it is step 3 below.)

On batching across sentences: "We do this already, no?" (Across rows, yes.)

On looking up a sentence's percepts once: "We (should) do this already."

On the hook on every saved tensor: "Easy win. Presumably we need it only in debug mode." (It
is needed for correctness; see §1 and question 1 of §5.)

On Python in the traced reading loop: "I think this is happening." (It is in item 1.3 and is
not being worked on now; it is step 5 below.)

On running reconstruction less often: "The cost of reconstruction is probably minimal, and
it's pretty important, so let's not do this." Reconstruction runs on every sentence.

## 3. The steps

0. **Measure first.** Take a profile of training on the math corpus with `data/BasicModel.xml`,
   on the MPS device, with the torch profiler (CPU and MPS activity) and `cProfile`. Train
   long enough that compilation is past. Record:
   - sentences per second (the "Packed training throughput" line);
   - per sentence: Python calls, calls into torch, host reads (`.tolist()`, `.item()`,
     `bool` and `int` of a tensor);
   - the share of time in each of: path scoring, the read, the optimizer step, the close,
     reconstruction, and the two hooks.

   Write it as `doc/benchmarks/2026-12-03-sentence-speed-baseline.md`. Each later step ends
   with the same measurement and adds a row to its table.
1. **No host read inside a sentence.** Go through the reads the profile finds, largest count
   first. A decision stays on the device as a mask or an index, and computation runs for all
   rows with the mask applied. A value the host truly needs is read once, at the sentence's
   end. Where a read only skips work for an empty row (`if not bool(x.any()): continue`),
   drop the skip and let the masked work run.
2. **Percepts through the bank.** Each `lookup_rows` call the profile shows inside a sentence
   reads the sentence's `PerceptBank` instead. A row that is not in the bank is a defect to
   report, not a reason to fall back to a lookup.
3. **The candidate paths as rows of the batch**, as the [item 1.5
   design](2026-11-14-item1-5.md#the-explore-paths-as-rows-of-the-batch-alec-2026-11-19)
   describes:
   - the greedy path and the `explorePaths` departures run as extra rows;
   - the opening and the greedy prefix are computed once and shared;
   - each path's parse and provisional memory are its own rows;
   - only the winner's rows are committed.

   The records held singly on the model (§1) become tensors with a path axis, and
   `ThoughtTrialState`'s save and restore go away for this loop. Do the same for
   `WholePaths`.
4. **The hooks, measured.** If step 0 shows them above a tenth of a sentence's time, make
   `saved_sentence_values` cheaper without changing what a backward reads. For example,
   freeze a parameter once per optimizer step rather than per save, and do not version-check
   tensors that no optimizer writes. If that is not enough, put question 1 of §5 to Alec.
5. **Python out of the traced reading loop.** This is item 1.3's line "No Python in the traced
   reading loop", minus `SymbolicSigma.bind`, which is gone. Prepare `_closure_plan` whenever
   a compile backend is set, and let `closure()` use it in eager runs too, so there is one
   path.
6. **The loop over packed slots.** With steps 1 to 5 in, the body of the loop at `Models.py`
   near line 21744 holds no host read. Run it as a `torch.while_loop`, or as a compiled
   body with a fixed slot count, as the word loops already are.

## 4. Rules

- One change at a time, each followed by the step 0 measurement and the targeted tests of
  the files it touches. Training results equal the current path's, to float tolerance, on a
  fixed corpus and seed. Report a difference with its cause; do not adjust the test.
- No skip, no xfail, no seed pinning, no loosened tolerance.
- No second code path and no setting that chooses between the old way and the new. The old
  way is removed in the same change.
- Every new default goes in `data/model.xml` and `data/model.xsd`. A constant set by hand is
  a power of two.
- Reconstruction runs on every sentence (§2).
- Docs describe what exists, in plain terms, with no history.
- Commit locally after each step, with a clear message. Do not push.
- The complete `make test` runs once, at the end. Do not change `bin/`, `test/` or `data/`
  while it runs.

## 5. Open with Alec

1. **If the hooks cost much after step 4:** they exist because packed sentences share one
   perception forward across several optimizer steps. The options:
   - keep them;
   - give each sentence its own perception forward (more forward work, no frozen copies);
   - one optimizer step per brick of packed sentences rather than per sentence (no frozen
     copies; changes "stepped once per sentence", [Architecture](../Architecture.md)).
2. **Batch size.** After steps 1 to 6, the batch that gives the most sentences per second may
   be larger than 28. Raising it changes how many sentences go into each step.

## 6. Text for the implementer

~~~
Twenty sentences a second (item 1.3; doc/plans/2026-12-03-item1-3-sentence-speed.md).

Read sections 1 to 4 of that plan first. Goal: training at 20 sentences per second on this
M4 Max with data/BasicModel.xml on the math corpus, from about 2 today, with the same
results. The time goes to host code, not arithmetic.

Step 0: measure, and write doc/benchmarks/2026-12-03-sentence-speed-baseline.md (sentences
per second; per sentence the Python calls, torch calls and host reads; the share of time in
path scoring, the read, the optimizer step, the close, reconstruction and the saved-tensor
hooks). Repeat the measurement after every step and add its row.

Then, one at a time, each committed locally with its targeted tests passing:
1. no host read inside a sentence: decisions stay on the device as masks;
2. a sentence's percepts read from its PerceptBank, not by lookup_rows;
3. the candidate paths (greedy plus explorePaths) as rows of the batch, per
   doc/plans/2026-11-14-item1-5.md "The explore paths as rows of the batch";
4. the saved-tensor hooks made cheaper if they cost more than a tenth, without changing
   what a backward reads;
5. _closure_plan prepared whenever a backend is set and used in eager runs too;
6. the loop over packed sentence slots (bin/Models.py, `for sid in range(slots.shape[1])`)
   as a while_loop or a compiled body.

Do not run reconstruction less often. No skip, xfail, seed pinning or loosened tolerance.
No second code path or switch. Defaults in data/model.xml and data/model.xsd, powers of two.
Do not push. Questions on design go to Alec with options (section 5 of the plan).
~~~
