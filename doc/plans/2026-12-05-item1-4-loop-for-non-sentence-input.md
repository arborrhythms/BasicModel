# Item 1.4: the loop for an input that is not a sentence (plan, 2026-12-05)

A plan only. Nothing here is built. It is step (2) of the order Alec approved on 2026-12-05
(hand-off `doc/plans/handoff/2026-12-04-item1-4-handoff.md`, lines 401 to 414): "the one loop
runs for an input that is not a sentence of words, the same round and the same
`_run_compose_loop`". Step (3), a look landing on what is not text, has its own plan and is
not written here; where this plan leans on it, that is said.

How this was made: by reading the code and the hand-off. No test was run and no Python that
imports the model was run. Line numbers are those of the working tree on branch
`item1-4-single-stage` over commit `83c0b850c2`, read while another session held uncommitted
edits in `bin/` and `test/`; they may have moved by a few lines. A statement marked "my
reading" is mine and not Alec's. What I could not determine by reading is listed in section 6.

## 1. Every way an input reaches the model without the loop

The loop is `Looks._run_compose_loop` (`bin/SentenceAttends.py:609-760`), entered only from
`Looks.run` (`bin/SentenceAttends.py:553-576`), which is called at one place:
`_run_sentence_word_bricks` (`bin/Models.py:22050`), and only where a reading walk exists
(`bin/Models.py:22029`). `_run_sentence_word_bricks` (`bin/Models.py:21485`) has one caller
(`bin/Models.py:23993`), taken where `_sentence_ends` is true (`bin/Models.py:22648`,
`23989`). `_sentence_ends` is set in `_sentence_run` to "the grammar is per-word and the
language layer has an operation layer" (`bin/Models.py:14658`) and cleared when the run ends
(`bin/Models.py:14715`). A grammar is per-word where it has an operator beyond the field's
and the substrate's (`bin/GrammarPhases.py:4-7`, `20-28`; `bin/Models.py:17680`).

So an input misses the loop on any of the paths below.

### 1.1 The numeric stem (`numeric_percepts`)

- When: `dataType` is `numeric`, the grammar is not per-word, and the grammar has no `pi` or
  `sigma` (`bin/Models.py:2256-2262`).
- What it does: `_forward_per_stage` returns `numeric_percepts.forward(inputData)` before
  anything else (`bin/Models.py:25425-25426`). `NumericPercepts.forward`
  (`bin/NumericPercepts.py:179-205`) reads the whole input once as an image's bank
  (`read`, `bin/NumericPercepts.py:41`), opens the field (`IntuitionField.open_field`, line
  188), makes the order-zero key, and reads the answer from that field
  (`outputSpace.read_field`, line 204).
- Looks: none chosen. There is no walk, no chooser call, no budget and no `done`. The one
  read of the whole input is, in my reading, what the hand-off calls the round of open
  attention.
- Composed: nothing.

### 1.2 The parallel body (`_forward_body` with `word_brackets` false)

- When: the grammar is not per-word and the numeric stem is not installed: a numeric input
  whose grammar keeps the substrate's `pi` and `sigma` (the defaults of `data/model.xml:596-621`,
  which `data/MM_xor.xml`, `data/MM_xor_fixture.xml`, `data/XOR_exact.xml`, `data/mnist.xml`
  and `data/MM_image.xml` inherit: each has `dataType` numeric and no rule of its own), and
  text with a field-only grammar or none.
- What it does: `_forward_body` dispatches on `word_brackets` (`bin/Models.py:18044-18046`)
  and otherwise runs the stages of `body_stages` over the whole slab
  (`bin/Models.py:18125` onward). `_chart_compose_at_C` is called at each stage
  (`bin/Models.py:18264`) and returns at once because `word_brackets` is false
  (`bin/Models.py:24737`); my reading is that this call is dead on this path.
- Looks, for text only: **a second loop of looks exists here.** Where the model has a request
  read, the grammar is not per-word and the input has text units, the stem keeps a bank
  (`bin/Models.py:17973-17982`) and the body then calls `ReadingMemory.read`
  (`bin/Models.py:18360-18364`). `ReadingMemory._memory_looks`
  (`bin/ReadingMemory.py:442-523`) is its own loop: each turn the same chooser's
  `choose_look` decides attend or done (`bin/ReadingMemory.py:462-464`), a request is made
  and one occurrence taken (lines 488-497), under a limit of
  `min(stm.capacity, attention_budget)` (line 456; the capacity handed at lines 570-571),
  run by `_reconstruction_while_loop` (line 521). Its docstring says it goes "by the compose
  loop's rule" (`bin/ReadingMemory.py:526-529`), but it is not `_run_compose_loop`: it has no
  rounds history, no interpretation choice, no fork, no rule columns and a limit of its own.
- Looks, for a numeric input: none.
- Composed: nothing. After the text loop the leaves are written to the idea stores and the
  heads consolidated to MTM (`bin/ReadingMemory.py:574-628`), on the host.

### 1.3 The per-word body outside a sentence's run

- When: the grammar is per-word but `_sentence_ends` is false. Since `forward` opens the run
  itself for a per-word grammar (`bin/Models.py:8475-8476`), and a language router always
  has an operation layer (an empty one is attached where no rule gave one,
  `bin/Language.py:10693-10694`), my reading is that this happens only where a test or the
  compiler calls an inner body directly. The hand-off found three such tests (its lines
  550-554).
- What it does: `_forward_body_per_word` (`bin/Models.py:24207`) chooses among four ways to
  carry the words (`bin/Models.py:24409-24446`):
  - the tensor pipeline, whose branch without a sentence transaction calls
    `TensorPeerWhilePipeline.run_cs_lanes_banked` (`bin/Models.py:23998-24015`; the pipeline
    at `bin/Models.py:1182-1396`), which calls `stage_cs_lang` once a word
    (`bin/Models.py:1354-1357`) with no `round_column`, so the stage runs no round
    (`stage_cs_lang`'s docstring, `bin/Models.py:23041-23066`);
  - `_run_peer_word_pipeline` (`bin/Models.py:24140`), "for older configurations";
  - `_run_aligned_word_chunk_loop` (`bin/Models.py:19105`);
  - `inputSpace.run_word_loop(self._per_word_body_step, ...)` (`bin/Models.py:24443-24446`).
  Then the root is read by `_stm_reduce_to_single_S` (`bin/Models.py:24603`), which takes no
  rule (`bin/Models.py:18819-18840`).
- Callers of `stage_cs_lang` in `bin/Models.py`: it is a local function of
  `_run_tensor_peer_word_pipeline` (defined at line 23041) handed to two places only: the
  sentence's bricks (line 23997, where the loop's callbacks call it as `compose_word`, for
  example line 21782) and `run_cs_lanes_banked` (line 24015). `grep` finds no other.
- Looks: none. Composed: nothing (no word is admitted without a sentence, and the stage runs
  no round).
- Seen while reading, not part of the question: `_peer_stage_c` still reads a word's rounds
  as the columns `3 * word + 0..2` (`bin/Models.py:19938-19944`), the layout the hand-off
  says is gone. The other session may already have this in hand.

### 1.4 A sentence with `attentionBudget` 0, or with a grammar that is not per-word

- `ModelAttention.stage_input` returns before a walk is made where the budget is 0
  (`bin/ModelAttention.py:353`) and where the grammar is not per-word
  (`bin/ModelAttention.py:386-388`); `_attention_open` stays `None`
  (`bin/ModelAttention.py:232`), so `reading_walk` is `None` (`bin/Models.py:21613-21614`,
  `21692`), no `Looks` is made (`bin/Models.py:22029`) and "no word is looked at, so none
  arrives and none is composed" (`bin/Models.py:22056-22057`). The request read is not
  installed at budget 0 (`bin/RequestRead.py:87`).
- Composed: nothing. This is what Alec's ruling asks of budget 0 (section 2).

### 1.5 A row that carries an image or a scalar inside a sentence

- An image joins the sentence's bank at the opening and is read once there
  (`bin/ImagePercepts.py:1-24`, `31-35`); a scalar joins the opening's field
  (`bin/SentenceField.py:87-88`).
- The loop does run for such a row, but its walk is over text units alone: the walk is a
  `SentenceReading` over spans of text (`bin/ModelAttention.py:347`, `380-383`), a look is
  offered only where a text unit is left (`bin/SentenceAttends.py:973-974`), and a row with no
  look and no rule is closed with `done` (`bin/Attention.py:102-108`). So, in my reading, a
  row that holds an image and no text takes the open look and then `done`; no look lands on
  the image. This is step (3)'s subject.

### 1.6 Thoughts

- `_run_public_thought` (`bin/Models.py:25035-25058`) is reached from `reason_about`,
  `think_about`, `answer_query` (`bin/Models.py:25085-25096`, `25131`) and from `ask` given
  a completed meaning (`bin/Models.py:10843-10844`). It refuses to run inside a sentence
  (`bin/Models.py:25043`, `5625-5627`) and calls `run_selected_thought`
  (`bin/Models.py:6015-6044`), which calls `_run_selected_thought_once`
  (`bin/Models.py:6046` onward).
- The thought episode at a sentence's end: `_resolve_answer` (`bin/Models.py:9083`) calls
  `_run_selected_sentence_thoughts` (`bin/Models.py:9150-9163`, `6611-6625`), one episode a
  row, after the loop has ended.
- What it is today: a loop of its own, on the host. A meter is made for each episode
  (`QueryWorkBudget(work_budget)`, `bin/Models.py:6084`) with the whole `attention_budget`
  again (`bin/Models.py:6617`, `25089`, `25096`, `25110`), so a sentence's thoughts are not
  charged to the turns its loop spent. The next operation is chosen by
  `_choose_selected_thought_action` (`bin/Models.py:5953`, called at 6098), and "conclude"
  ends it (`bin/Models.py:6058-6060`).
- Looks: none. Composed: no compose rule of the loop is taken. Whether a thought executor
  calls a compose kernel inside itself I did not trace (section 6).

### 1.7 Stored truths

- `store_truths` (`bin/Models.py:7107-7153`) calls `_store_truths_into_ltm` (7155-7164),
  which calls `_ltm_ingest_truth_texts` (7221-7281). Each text is run as one batch through
  `runBatch` (`bin/Models.py:7260-7265`); `provision_ltm` does the same (`bin/Models.py:7212`).
- So a stored truth is a sentence, read by whichever path the model's configuration gives a
  sentence: through the loop where the grammar is per-word and the budget is above 0. It is
  not a path of its own. Where the reading closes no clause, ingestion raises
  (`bin/Models.py:7266-7267`), which is what a model on paths 1.2 or 1.4 would meet, in my
  reading.
- Composed: what the sentence's loop composes.

### 1.8 Questions and prompts

- `ask` with questions (`bin/Models.py:10832` onward) installs the question's context on the
  choosers and runs the ordinary forward; the sentence's bricks install the same context
  (`bin/Models.py:21510-21517`). `understand` (`bin/Models.py:8927-8932`), `infer` and
  `_infer_ir` (`bin/Models.py:7283-7324`) and `answer_query` given text
  (`bin/Models.py:25122-25128`) all go through `forward`. So the text of a question or a
  prompt is a sentence on the model's ordinary path.
- The answer is then made outside the loop, in two ways: the field at `done` reversed once
  where no generate rule and no thought operator runs (`LanguageSpace.answers_once`,
  `bin/Language.py:12092-12102`; `Output.single_output`, `bin/Output.py:99`), or the generate
  walk `_output_generate_walk` (`bin/Models.py:13524`), a loop of its own
  (`_reconstruction_while_loop`, `bin/Models.py:13876`) on a budget of its own
  (`generateBudget`, `data/model.xml:54`, `bin/Models.py:1731-1734`).
- `think` (`bin/Models.py:11106`) was not read.

### 1.9 A correction to the task as it was put to me

`data/XOR_grammar.xml` is not a numeric input. Its `dataType` is `embedding`
(`data/XOR_grammar.xml:28`) and its grammar has word operators (`not`, `conjunction`,
`disjunction`, `interpret`, lines 121-124), so it is a sentence of words read through the
loop. The numeric XOR configurations are `data/MM_xor.xml`, `data/MM_xor_fixture.xml` and
`data/XOR_exact.xml`, on path 1.2. The only uses of `inputSpace.model_type` in
`bin/Models.py` are reports and the choice of a codebook to decode with (lines 5406, 11382,
25609); none chooses a path of the forward. The path is chosen by the grammar's phases and
by `numeric_percepts`, not by `model_type`.

### 1.10 Summary

| Input | Path today | A loop? | Composed |
|---|---|---|---|
| Numeric, no substrate rule | `NumericPercepts.forward` | none | nothing |
| Numeric, substrate rules | parallel body | none | nothing |
| Text, field-only grammar | parallel body, then `ReadingMemory.read` | a second loop of looks | nothing |
| Per-word body outside a run | one of four word carriers | none | nothing |
| Sentence, budget 0 | bricks with no walk | none | nothing |
| Image or scalar in a sentence | joined at the opening | the loop, looks on text only | by the text's rounds |
| Thought (public, or at a sentence's end) | `_run_selected_thought_once` | a host loop of its own | no compose rule |
| Stored truth | `runBatch` as a sentence | the sentence's | the sentence's |
| Question or prompt (text) | `forward` as a sentence | the sentence's | the sentence's |
| An answer of several outputs | `_output_generate_walk` | a loop of its own | generate rules |

## 2. What the hand-off already found

From "The loop outside a sentence" (hand-off lines 519-598) and "Built after the rulings"
(lines 791-823):

- `_sentence_ends` is false for a grammar with no word operator and where an inner body is
  called directly. A recorder over the whole suite at `5d123aa31d` found 47 tests in 25 files
  on that side, none with an image: 44 with no word operators (15 numeric, 29 text with a
  field-only grammar or none) and 3 with a full grammar whose inner body is called outside a
  run. The 29 text tests "do take looks, inside a run, with nothing to compose". The hand-off
  does not name the loop they take; it is the one in `ReadingMemory` (1.2 above; my finding).
- Outside a run the recorder saw 5 compose choices in the whole suite and none applied.
- What the loop needs that these forwards lack: a walk to look with (it is a `SentenceReading`
  over text units); a chooser; the sentence transaction (fork, journal, fields,
  reconstruction); the request read and the attention meters; a turn limit. Its closing
  words: "a walk whose units are not text, a chooser where there is no operation layer, and
  a decision on what the transaction is for such an input. Its plan is not written yet."
- Built since: budget 0 opens no walk, so no word arrives and nothing is composed; the
  arrival by a word's number is removed; `_stm_word_rounds` and `_stm_operation_step` are
  gone and `_stm_reduce_to_single_S` takes no rule; the stage runs no round unless the loop
  asks for one; the trace's columns are the loop's rounds.
- Question 8 of the hand-off is open: "A model with no operation layer has no chooser. What
  chooses attend, output and done for it".

Alec's words that this plan rests on, all 2026-12-05, as the hand-off relays them:

- "So animus in particular? I've watched animus, he looks all around even if he isn't
  thinking, so he must have an attention loop also (even if he doesn't use language)."
- "it has an opportunity to think and act, even if that is nonverbal. But 'words arriving'
  doesn't happen; attention is directed via some conceptual activation, and the attention
  dictates what animus sees".
- "The mental operations are basically flat in the sense that any can be chose, but based on
  the needs/offers that rule some possibilities out explicitly, only some can be chosen.
  attend() can be chose by animus or basic. output() can be chosen even without attending,
  since there will always be a round of open attention, per Chapa Chokyi Sengye. So all
  mental operations count against the budget, attend() as well as interpret()".
- "The real line is symbols, not recursion, and those are necessary for language."
- "Sounds great, please code it up." (to the order of three steps of which this is the
  second).
- "The three-rounds stuff is removed, dont preserve its legacy." and "we are test-heavy at
  this point."
- From 2026-12-04, as the hand-off's line 106-107 puts it and not in his words: a look may
  land on a fixation no word names, and its leaf is kept unnamed.

The relaying session's readings (theirs, not his) that I take as given and mark where used:
the open attention round is not charged, since it is not chosen; one budget, every chosen
operation charged to it.

## 3. The design proposed

All of this section is my proposal.

### 3.1 One presentation, three parts

Every input the model is given is one **presentation**: an opening, the loop, a close.

1. **The opening** reads the whole input up once with attention fully open, and leaves a
   field, a bank of occurrences and the open look's percepts in STM. This is the round of
   open attention. It is not chosen and (the relaying session's reading) not charged. It is
   where inputs differ, because senses differ: text has the lexical stem and its bank; a
   numeric input has `NumericPercepts.read`; an image joins the bank
   (`ImagePercepts.perceive`); a thought has no sense and its opening is its meaning already
   in STM. A difference of sense here is not a second path through the loop.
2. **The loop** is `Looks._run_compose_loop`, unchanged in its round: one menu, scored by the
   one chooser, held back by the flags (`rule_available`) and the needs
   (`operator_needs`, `bin/Language.py:6595-6611`), each chosen operation a turn of
   `attentionBudget`.
3. **The close** runs when every row has taken `done` or spent its turns: the answer is read
   from the field as it stands at `done`, memory is committed, the reconstruction is charged.

What decides the menu of a presentation is only what its row holds: occurrences left to
look at, nodes on the vine, nodes in the tree. The loop never asks what kind of input it
has. There is no test of `model_type`, `numeric_percepts`, `word_brackets` or
`_sentence_ends` inside `Looks`, and after the last step none in the driver that calls it.

### 3.2 What a look, the budget and `done` are, for each input

| Input | A look (`attend`) | Budget | `done` |
|---|---|---|---|
| Sentence of words | as today: a request, one fixation on a text unit of the bank | `attentionBudget` | as today |
| Text, field-only grammar | the same look; its leaf is kept (unnamed where no word names it) | `attentionBudget`, in place of `min(stm.capacity, attentionBudget)` | the row's rounds end; its leaves are consolidated as `ReadingMemory.read` does today |
| Numeric input | until step (3): none is offered, because no occurrence the walk can land on is left. After step (3): one fixation on a reading of the numeric bank (a place, a thing, the bracket) | `attentionBudget` | the answer is read from the field at `done` (`outputSpace.read_field`): the opening's field where no look was taken, as today |
| Image or scalar in a sentence | until step (3): text units only. After it: any occurrence of the one bank | the sentence's | the sentence's |
| Thought | none: a thought has no bank, so `attend`'s need (an occurrence left) is not met. Its operators read nodes of the tree, and `query` reads LTM | see 3.4 | where the row takes `done`; today's "conclude" (question 5) |
| Stored truth, question, prompt | they are sentences | the sentence's | the sentence's |

So "what is left to look at" stops being "a text unit not yet accepted"
(`bin/SentenceAttends.py:973`, `699`) and becomes "an occurrence of the row's bank not yet
looked at". `ReadingMemory` already counts it that way (`left = bank.activity > 0`,
`bin/ReadingMemory.py:457`; a look takes what it saw out of `left`, lines 507-508). For a
sentence of words the two must give the same rounds, which is the check of step 2 below.
The plan for step (3) decides how a look lands on an occurrence that is not text; this plan
only makes the loop run where today there is none, with `attend` held back by its need
where nothing can yet be landed on.

### 3.3 The menu where no word operator is offered

Alec's ruling names attend, output and done. On the branch today the loop's menu is attend,
done, the fragments and the compose rules (`bin/SentenceAttends.py:850-854`); `output` is not
yet an operator of the loop (hand-off item 5, not built). So:

- Until item 5 is built, the loop for a non-sentence input chooses among `attend` and
  `done`, and the answer is read once at the close, as `single_output` does for a sentence
  today. With the default `rulesAvailable` of `* -done` (`data/model.xml:640`) and `attend`
  not offered, the round's choice is `done` at round 0 ("where none, `done` is",
  `bin/Language.py:7051-7052`; `bin/Attention.py:102-108`), nothing is charged, and the
  answer is the opening's. My reading is that a numeric model then computes what it
  computes today, which is what makes step 3 below checkable as an equality.
- When item 5 is built, `output` joins this menu with no further work here, because the
  menu is the same menu.

### 3.4 The budget

One number, `architecture.attentionBudget` (`data/model.xml:129`, `data/model.xsd:331`),
for every presentation. No new constant is proposed. Three limits that stand beside it today
go as their paths join the loop, and none is replaced by another default in code:

- `min(capacity, model.attention_budget)` in `ReadingMemory` (`bin/ReadingMemory.py:456`);
- the default `work_budget=32` in the signatures of the thought entries
  (`bin/Models.py:6015`, `6046`, `25035`) and the fallbacks `getattr(self,
  'attention_budget', 32)` (`bin/Models.py:3789`, `9152-9156`, `10844`), which are defaults
  held in code and not in `data/model.xml`;
- `generateBudget` (`data/model.xml:54`), when item 5 makes the generate walk rounds of the
  loop.

For a thought: a thought operator taken by a round of the loop is charged to the row's
turns like any other. Whether a public thought, called with no sentence, is a presentation
with a full budget of its own is question 4.

### 3.5 The chooser and the transaction

- The chooser is the language layer's operation layer for every presentation. One exists
  wherever a language router exists (`bin/Language.py:10693-10694`). No second chooser is
  proposed. A model with no language layer at all is question 3.
- The loop writes through seven callbacks, `compose_state` (`bin/SentenceAttends.py:616`,
  built at `bin/Models.py:22047-22049`): open, arrive, close, record, take a round, the
  closing cap, and the rules a round could take. A non-sentence presentation hands the loop
  the same seven from the same builder. Where the grammar has no compose rule the loop asks
  for no rule columns (`Looks._rule_columns`, `bin/SentenceAttends.py:929-935`) and "take a
  round" is never called; this is how the loop already runs for a model whose language
  space has no compose availability.
- `Looks.begin` returns with nothing to do where the row has no bank
  (`bin/SentenceAttends.py:845-846`), and `run` then skips the loop (line 570). Under this
  design a presentation always has a bank, possibly with no occurrence the walk can land
  on, so that the round at which `done` is taken is still a round of the loop and is
  recorded.
- No host read is added inside the loop. What `ReadingMemory.read` does on the host after
  its loop (`.tolist()` and a store append a row, `bin/ReadingMemory.py:574-608`) moves to
  the `record` callback, which runs after the loop as the sentence's does
  (`bin/SentenceAttends.py:757-760`); it stays a host read after the loop, to be listed with
  the others in the hand-off's "Host reads left in a sentence's path".

## 4. Steps, in order

Each step leaves the tree passing its tests. No test is skipped or marked xfail, no seed is
fixed and no tolerance is loosened; where results change by design the test is rewritten to
state the new behaviour, and where a test exists only for what is removed it is deleted
(Alec: "dont preserve its legacy", "we are test-heavy at this point"). The equality check
is the hand-off's (lines 514-517): the canonical lesson and the ladder, eager and compiled,
every tensor saved on the commit before and after; `member_cut` buffers never match.

**Step 1. The per-word body outside a run joins the run.** The branch that calls
`run_cs_lanes_banked` with a stage that runs no round (`bin/Models.py:23998-24015`) goes;
`_run_tensor_peer_word_pipeline` always goes through `_run_sentence_word_bricks`, and a
per-word body entered with no run active opens one, as `forward` does
(`bin/Models.py:8475-8476`). `sentence_transactions` (`bin/Models.py:22648`) no longer
chooses a path.
- Tests that change: `test_item14_loop_takes_rules::test_outside_a_sentence_no_compose_rule_is_taken`
  (its claim, and the docstring the hand-off says is wrong, go; in its place, if anything,
  that a body called directly reads through the loop);
  `test_output_walk::test_reverseoutput_evaluation_uses_its_policy_with_input_trace_present`;
  `test_medium_term_memory::test_complete_forward_body_does_not_access_the_pool`.
- Tests that may go with what is removed: those of `run_cs_lanes_banked` itself in
  `test_peer_pipeline.py` and `test_per_word_capture_gate.py` (both name it). Whether the
  other three word carriers of 1.3 go in this step is question 2.

**Step 2. "Left" is read from the bank.** In `Looks`, the rows that can look and the
closing test read "an occurrence of the bank not yet looked at" in place of "a text unit
not accepted" (`bin/SentenceAttends.py:699`, `973-974`, `1040`). For a sentence of words the
rounds must be equal to the commit before, by the equality check. No test should change;
this step exists so that step 3 and the plan for step (3) have one definition to stand on.
If equality cannot be had (a bank holds occurrences below the word that no look takes),
the step stops and reports, and the definition is put to Alec.

**Step 3. The numeric stem as a presentation.** `NumericPercepts.forward` becomes the
opening only; the driver then runs the loop and the close. With nothing the walk can land
on, the choice at round 0 is `done` and the answer is the opening's.
- Check: equal to the commit before on the numeric tests, by saved tensors.
- Tests that change: one new test, that a numeric forward records a round of the loop whose
  action is `done` and charges nothing. The files that build a numeric stem, to be run:
  `test_item16_alphabet`, `test_item16_things`, `test_item16_values`,
  `test_item14_unit_delay`, `test_item14_full_matrices`, `test_item14_text_and_intensity`,
  `test_item17_code`, `test_item17_symbols`, `test_item17_one_reconstruction`,
  `test_item18_fields`, `test_item18_places`, `test_item18_perceptual_scalar`,
  `test_one_attention`, `test_item20_round2_inverse`, `test_item20_round6_reverse`.
- Needs first: an answer to question 3 if any of these models has no language layer, and to
  question 1 (the request read at a presentation with nothing to look at).

**Step 4. The grammar-free text reader joins the loop.** `ReadingMemory._memory_looks` and
its limit go. `stage_input` opens a walk for a grammar that is not per-word
(`bin/ModelAttention.py:386-388` goes), the parallel body's stages become the opening, and
the looks are `Looks.run`'s with no rule column. `ReadingMemory.read` keeps what it does
after its looks (leaves to the idea stores, heads to MTM), fed from the loop's history.
- Results differ by design: the limit is `attentionBudget`; the look has the loop's
  interpretation choice where today every content fixation is kept (question 6).
- Tests that change: `test_item17_reading_memory`, `test_item135_look_history`,
  `test_sentence_batch_retention`, `test_word_concept_pool` (the four that name
  `ReadingMemory` or `_reading_heads`), and of the hand-off's 29: `test_item17_echo`,
  `test_item17_request_read`, `test_item17_one_reconstruction`. The rest of the 29 are to be
  run; I did not read which of them assert on looks.

**Step 5. The parallel body for a numeric input with substrate rules** (the configurations
of 1.2: `MM_xor`, `XOR_exact`, `mnist`, `MM_image`). The stages become the opening, then
the loop and the close as in step 3.
- Check: equal to the commit before.
- Tests to run: `test_basicmodel` (the 12 the hand-off counts), `test_mm_xor`, `test_mnist`,
  `test_compiled_word_chunk`, `test_item14_text_and_intensity`.
- This step waits on question 7 (whether a model with no order-zero field and no bank is in
  scope at all).

**Step 6. Thoughts.** Not planned in detail here: it is hand-off items 6 and 7 (the episode
on tensors, then the thought operators applied by the loop, "the end-of-sentence episode
goes"). What this plan adds for them: a public thought is a presentation whose opening is
its meaning placed in STM and whose bank is empty, so its menu is the thought operators,
`query`, `output` and `done` by the needs alone; `_run_public_thought` then calls the same
driver. Tests: the files that call `_run_public_thought`, `think_about`, `reason_about`,
`answer_query` or `run_selected_thought` (25 files by `grep`, among them
`test_normal_thought_controller`, `test_unified_thought_controller`,
`test_thought_operation_catalog`, `test_query_phase_permissions`, `test_item6_2_thinking`).

**Step 7. The answer of several outputs.** Hand-off item 5; with it `output` is on the
menu of every presentation and `generateBudget` goes.

Ruled by Alec for this step, 2026-12-05 (added after the plan was written): "Calling
output if it has not been called has an extra operator cost. But it is the only way to emit
behavioral sequences." The relaying session's reading, not his words:
- `output` is an operator of the loop's menu, charged as any other, and the only way
  anything is emitted. The answer the pipeline makes after the loop without a choice
  (`WholePaths.output` wherever there is a supervised answer, and `Output.single_output`)
  goes with this step; there is no second way to answer.
- A row that has not taken `output` by its last action is forced to it before its forced
  `done`, so every path has an answer and the gradient of its error. The forced `output`
  pays the operator's cost and one more `operatorCost` (twice a chosen one): no new
  constant, and the chooser has a reason to take it itself.
- Silence scored as an output of zeros is kept as a meaning and moves into the output
  layer. Alec, 2026-12-05: "Silence scored as all zeros is great, but where would that
  error be introduced if not in the output layer?" With the forced call the output layer
  runs for every path: a row that read nothing emits about zero and gets about that same
  error, now with a gradient through the layer and what the row read. What goes is only
  the special case outside the layer that writes a constant empty answer
  (`Models._output_target_cost`, the branch for no bytes made, `bin/Models.py:10256-10260`),
  and only if the forced call makes it unreachable.
- `Language.operator_ceiling` counts the forced `output` at its doubled cost, so MAX_N and
  the answer's weight (`WholePaths.answer_part`) stay above the most a path can pay.
- In the order of learning `output` opens at 1.0 (`data/lessons/age-chart.json`, the first
  row's `opens`), which stands; before it opens a row cannot choose it and pays the forced
  one's cost on every path alike.

**The ruling above on the forced output's extra cost is under revision** (Alec, later on
2026-12-05, tentative): "So if we have a pop() to think and an output() to act, we should have a drop() just to
do nothing (any forced output on that would be zeros). It might be better not to have a
cost for output, and let the network learn that calling output reduces error. Because
output should be optional; meditation, for example, should reward observation without
output." As the relaying
session reads it: a third way to take the front of the formula, `drop()`, by which a row
is silent; no operator cost on `output()`, the answer's error teaching whether to emit;
and with that the extra cost on a forced output would be withdrawn, the forced final
output staying as the place the error enters. The reading and the questions it raises are
in the push/interpret plan, section 4a. Nothing is built from either version.

A design note from Alec for this step, 2026-12-05, not built and not yet a ruling on how:
"Before we were building the tree by writing operators and push()ing words that we
found. The execution of that WFF is thought, pop()ing words in order. That will reduce the
tree to an M0 or M1. So if words happen as that pushing and popping (which makes it a FIFO
instead of a stack), perhaps we can model output() as something that does a pop(), but that
executes it on the output network rather than the thought network." The relaying session's reading and the questions it raises
for him (one element or the whole formula for each `output()`; whether an output pop
consumes; what it emits from a reduced M0 or M1; how the result of a stage is put back at
the front; how it meets `TreeEvaluation.evaluate`, the output walk and `output.thought`)
are set out in `doc/plans/2026-12-05-item1-4-push-and-interpret.md`, section 4a.

**After every step:** the set of files the hand-off lists under "Picking this up", and one
note in the hand-off of what was built and what differs.

Steps 1 to 3 need nothing from the plan for step (3). Steps 4 and 5 can be built before it
but gain their looks on what is not text only with it.

## 5. Questions for Alec

These are questions. None is decided here.

1. **The open round and what it leaves.** Is the round of open attention uncharged, as the
   relaying session read your words? And is what it leaves in STM a node that `output` can
   read, so that "output() can be chosen even without attending" holds by the needs
   (`output` needs a node in the tree, `bin/Language.py:6550-6556`)? I did not trace whether
   the opening's kept percepts count as such a node today (section 6).
2. **The word carriers that take no loop.** `_run_peer_word_pipeline`,
   `_run_aligned_word_chunk_loop` and `run_word_loop(_per_word_body_step)`
   (`bin/Models.py:24427-24446`) carry words with no loop. Do they go with the three rounds'
   legacy, or does some configuration you still want reach them?
3. **A model with no language layer** (hand-off question 8). Should every model that is
   given a budget have the operation layer, with no rule where its grammar has none, so that
   one chooser serves every presentation? Or is a model without a language layer outside
   the loop by definition?
4. **A thought's budget.** Does a thought at a sentence's end spend the turns the sentence
   has left, and a public thought, called with no sentence, have `attentionBudget` of its
   own as a presentation?
5. **`done` and "conclude".** In a thought, is `done` the same act as today's "conclude",
   or is "conclude" an operator the row takes before `done`?
6. **Looks in a grammar with no `interpret`.** For text read by a field-only grammar, is
   every look's leaf kept (as `ReadingMemory` keeps every content fixation today), or does
   the look's interpretation choice stand between the look and the leaf, as in a sentence?
   Your `push()` ruling bears on this; its plan is not written.
7. **Dense models with no bank.** A numeric model on the parallel body with mixing binding
   may have no order-zero field and no occurrence bank. Is it a presentation with an empty
   bank (the loop runs one round and takes `done`), or is it the substrate alone and not a
   mind that looks?
8. **A numeric answer after looks.** Once looks can land on a numeric input (step (3)), is
   the answer read from the field at `done`, which is what the looks took in, or from the
   opening's field of the whole input? For XOR the first asks the model to learn to look at
   both inputs, or to stop at once.
9. **What is left to look at.** Is "left" every occurrence of the bank, or the readings a
   name can be given to (words, things, places)? Step 2's equality for sentences depends
   on it.
10. **`query` and replay.** You said "calling query() from LTM would be able to replay
    sequences from cold storage". In a thought, is a `query` that brings a frame back a
    kind of look (it fills `attend`'s place for an input with no senses), or only a tree
    operator?
11. **Stored truths on a model that closes no clause.** `store_truths` raises where the
    reading closes no clause (`bin/Models.py:7266-7267`). For a grammar with no reducing
    operator (the Animus line you drew), should a truth be storable at all?

## 6. What I could not determine by reading

- Whether any shipped or tested configuration has no language layer, so that
  `_stm_reducer()` is `None` (`bin/Models.py:18458-18461`).
- Which tests today reach the three older word carriers of 1.3. The hand-off's recorder
  counted the tests on the side where `_sentence_ends` is false, not by carrier.
- Whether the opening's kept percepts (`Looks._keep_look(..., opening=True)`,
  `bin/SentenceAttends.py:915`) are a node that `operator_needs` counts as "a node in the
  tree".
- Whether any thought executor of `bin/Queries.py` calls a compose kernel inside itself.
- Whether the numeric models of step 3 have what `Looks.begin` reads: `_sentence_open_fields`,
  a sentence bank on `perceptualSpace`, `_attention_word_concepts`
  (`bin/SentenceAttends.py:823-825`). The numeric stem keeps its field at `_numeric_field`
  (`bin/NumericPercepts.py:203`) and I did not find where, or whether, it sets a bank the
  loop could hold.
- That steps 3 and 5 are equal to the commit before. It follows from my reading of the
  round's choice with nothing offered; it has not been run.
- `think` (`bin/Models.py:11106`) and the serving layer were not read.
- Whether `_chart_compose_at_C` and `_chart_compose_per_word` (`bin/Models.py:24668`, `24703`)
  are dead. By `grep`, the first is called only from the parallel body, where it returns at
  once, and the second has no caller under `bin/` but an assignment in
  `bin/eval_fineweb_learning.py:47`.
