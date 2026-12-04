# One stage of grammar (item 1.4, a trial)

A trial of a grammar with one stage: at every round of one loop the model chooses one
operator from the whole inventory, held back only by what the operator needs to run. It is
built on a branch and measured against `main`; it has no switch.

## 1. What the code does today

A sentence passes through four stages, each with its own menu.

| Stage | Driver | Menu |
| --- | --- | --- |
| Looks | `Looks._run_compose_loop` (`bin/SentenceLooks.py`), one `torch.while_loop` | `attend`, `done`, a fragment; then `interpret` at the look |
| Compose | `compose_word` (`bin/Models.py`): three rounds after each word, then up to `2 × stmCapacity` closing rounds | the compose rules of the grammar, and STOP |
| Thought | `ThoughtClosing.close`, once for each row at the sentence's end | the `<thought>` list of the grammar |
| Generate | `WholePaths.output`, `_output_generate_walk` | the generate rules, `output`, `name` |

- **Choosers.** Looks, `interpret`, compose and thought share one network
  (`OperationSelectionLayer.chooser`, `select_logits`), each reading its own rows of it.
  Generate has a linear layer of its own (`GeneratePolicy`).
- **What holds an operator back today.**
  - Every operator has a flag (`rule_available`, set by `rulesAvailable`, `* -done`).
  - A binary rule needs the next stack position occupied; a unary needs its own
    (`OperationSelectionLayer.forward`, the `live` masks). `bind` needs one item.
  - STOP is held while the stack is deeper than its allowance (`ClauseScope.slots`).
  - Swap acts on the newest pair only; a unary may not follow its own inverse.
  - `attend` needs a word left and budget left (`can_attend`).
  - Thought runs only at a completed sentence; with an open slot at the root only eight
    of its operators are candidates (`ThoughtStream._candidates`).
  - Generate needs an idea made from the sentence's end state
    (`_materialize_answer_idea`); with none it raises.
- **STM** (`STMChunks`, `bin/Memory.py`). `stmCapacity` slots (8) for each row. There is no
  top pointer: each slot holds its own stack position (`STACK`, 0 newest, -1 off the stack)
  and `DEPTH` counts the slots on the stack. A push takes a free slot, else the oldest slot
  off the stack; with every slot on the stack nothing is written, and compose keeps one
  free by an allowance of capacity less one. No operator copies a slot to the top. A slot
  is read by position (`at`, `peek`) or by content (`locate`, `bind_menu`).
- **Resets.** A soft reset (`soft_reset_rows`) clears the slots on the stack at each
  sentence. A hard reset (`dispatch_per_row_reset`) at a document's end clears the stacks
  and the discourse.
- **`query`** is a thought operator only: it reads LTM by the key at the top of STM and
  pushes the frame it finds (`ThoughtLTMCapability.query`, `push_recalled`).
- **Budgets.** Looks `attentionBudget` (32); compose three rounds a word and the closing;
  thought `attentionBudget`; generate `generateBudget` (32). Their sum is `MAX_O`
  (`Language.operator_ceiling`), 1,072 at the defaults.
- **Costs.** Each operator pays `operatorCost` (`operator.application`); taking none pays
  `MAX_N` (`compose.not_trying`); what is left on the stack pays `compose.load`.

## 2. Alec's words (2026-12-03)

"I think we might need a more flexible single-stage grammar, and we make better training to
compensate for the reduced structure.

So please try a run in which all operators are available at the system2 stage, with some
limitations:
* unary and binary operations cannot be called unless there are one or two words in STM.
* allow a query on STM that allows a rehearsal loop by pulling some start event and writing
to the top of the stack. So querySTM() with the content of stm 8 would copy it to TOS,
pushing the stack (and loosing the last item in the stack).
Hard resets should reset the stack as usual.
* generate methods would need an idea to generate from.
* not sure what other constraints we need in operations."

Earlier the same day, on thought without words: "some grammatical operators make or operate
on words, and others do not require words. Things that do not require words, only concepts:
attend(), query() on LTM for a concept similar to that found with attend(), output(),
next() ..." and "make the while loop the only path".

## 3. The design

### 3.1 One loop, one menu

The loop of `Looks._run_compose_loop` is the only loop of a sentence. At each round the one
chooser gives a score to every operator of `rule_names`, and one is taken:

- `attend`, `done`, the fragments;
- `interpret`;
- every compose rule, binary and unary;
- every thought operator;
- every generate rule, `output` and `name`;
- `querySTM` (3.3).

The three compose rounds after a word, the closing rounds, the one thought episode at the
sentence's end and the generate walk go: each is the loop choosing those operators at the
rounds it likes. The loop ends when `done` is taken or its budget is spent. STOP goes with
the compose rounds; `done` is the one end.

The generate layer (`GeneratePolicy`) goes into the chooser as rows of it, so one network
scores the whole menu.

### 3.2 What an operator needs

An operator is on a round's menu where what it reads exists. Each need is a comparison on
the row's state, with no host read. There is no other limit: no stage, no order of
operators, no deadline.

| Operator | Needs |
| --- | --- |
| a binary rule | two items on the stack (`DEPTH` 2 or more) |
| a unary rule, `interpret` | one item on the stack |
| `attend` | an occurrence left in the input |
| a thought operator | the items it reads: one for a unary, two for a binary; `query` one, its key |
| a generate rule, `output`, `name` | an idea: one item on the stack, which it generates from |
| `querySTM` | one slot held, on the stack or off it |
| `done` | nothing |

"Words in STM" is read as items on the stack, whatever made them: a word read, a look's
concepts, a frame recalled from LTM, a copy made by `querySTM`. So a row with no word read
can `attend`, `query`, and `output` what it found.

An operator whose flag in `rule_available` is down is on no menu, as today; the trial runs
with every flag up (`rulesAvailable` of `* *Fragment`).

### 3.3 `querySTM`

`querySTM` copies one held slot to the top of the stack.

- **The slot** is chosen by content: the chooser's state at the round is matched against
  each held slot's content, and the best match is taken (a score for each of the
  `stmCapacity` slots, as `bind_menu` scores slots today).
- **The push.** Every item on the stack moves one position deeper and the copy takes
  position 0. Where the stack is full the item at the last position leaves the stack; its
  slot stays held off the stack until a later push takes it.
- **The copy** has the source's content, `.where`, `.when`, identity and timeline, and its
  read count raised by one. It is the same event, held again.

Worked on a stack of four positions, newest first:

| Before | Call | After | Left the stack |
| --- | --- | --- | --- |
| `c b a -` | `querySTM` → `a` | `a c b a` | nothing |
| `d c b a` | `querySTM` → `a` | `a d c b` | `a`, the original |
| `d c b a` | `querySTM` → `c` | `c d c b` | `a` |

The second row is the rehearsal loop: the start event comes back to the top and the stack
turns by one. A hard reset clears the stack as it does today; a soft reset at a sentence's
end clears the slots on the stack as it does today.

### 3.4 What changes in STM

A push on a full stack drops the last item, for every push and not for `querySTM` alone, so
that `attend` on a full stack is not a round that does nothing. The allowance of capacity
less one, and the mask that holds STOP while the stack is over it, go.

### 3.5 Costs and budget

- One budget for the loop: `MAX_O`, the sum of today's budgets, so the trial has the same
  room as `main`.
- Each operator taken pays `operatorCost`; taking none pays `MAX_N`; the answer pays its
  error; what is left on the stack at `done` pays `compose.load`. All as built.
- Reconstruction is taken at every sentence, as built.

### 3.6 Training

The structure removed is replaced by lessons, in this order, each read until what it
teaches is learned:

1. one word alone, said back (`attend`, `output`, `done`);
2. two words, both read, both said back in order;
3. a word and a rule (a binary rule taken where two items are held);
4. a sentence of the math corpus answered;
5. rehearsal: a sentence longer than the stack answered about its first word.

Each lesson has a supervised answer, so the answer's error is what rewards reading.

### 3.7 What the trial measures

Against `main`, on the same sentences and the same number of them:

- lessons 1 to 4 reached, and the number of readings each took;
- the loss and the reconstruction error on the graded math corpus;
- operators taken a sentence, by operator;
- sentences a second.

## 4. Steps

0. A toy of the stack: the push that drops the last item, `querySTM`, the two resets, and
   the masks of 3.2 on a hand-written run. In `doc/plans/` beside this file.
1. STM: the push that drops the last item; `querySTM` and its slot scores; tests on the
   three rows of 3.3 and on both resets.
2. The menu: every operator scored at every round by the one chooser; the masks of 3.2;
   the generate rows in the chooser. A test for each row of the table.
3. The loop: the compose rounds, the closing, the thought episode and the generate walk
   removed; the loop's budget `MAX_O`; `done` the one end. Each row of the brick at its own
   word (the two places in `bin/Models.py` that give every row one word: the numeric
   models' per-word step and the eager branch of `compose_word`).
4. The lessons of 3.6, and the measures of 3.7 written to `doc/benchmarks/`.

## 5. Rules

- Built on a branch, `item1-4-single-stage`; no switch between the two grammars. It is
  merged or left by Alec's word after the measures.
- No operator is held back by a rule other than a need of 3.2.
- No host read inside the loop.
- Every default in `data/model.xml` and `data/model.xsd`; a constant set by hand is a
  power of two.
- No skip, no expected failure, no fixed seed, no loosened tolerance.

## 6. Open with Alec

1. **The slot `querySTM` takes.** By content, as in 3.3 (Claude's reading of "with the
   content of stm 8"), or by position, the chooser naming one of the eight?
2. **A push on a full stack.** Every push drops the last item, as in 3.4, or `querySTM`
   alone, the others held as today?
3. **The copy's `.when`.** The source's, as in 3.3, or the round at which it is copied?
4. **An idea to generate from.** One item on the stack, as in 3.2, or only an item that a
   rule has reduced?
5. **The rules that stay.** Swap on the newest pair only, and no unary after its own
   inverse, are kept in 3.2's spirit as needs of the operator, or go with the rest?
6. **The sentence's end.** A soft reset clears the stack at each sentence as today, or the
   stack carries across sentences until a hard reset, which rehearsal across sentences
   would need?
7. **The thought operators' limits.** With an open slot at the root only eight are
   candidates today. Kept as a need, or gone?

## 7. Text for the implementer

~~~
Read doc/plans/2026-12-03-item1-4-single-stage-grammar.md, sections 3 to 5, and build its
steps 0 to 4 in order on branch item1-4-single-stage, committing each step.

Where to work: bin/Memory.py (STMChunks: deposit, allocate_chunk, apply_choice,
soft_reset_rows), bin/Language.py (OperationSelectionLayer: select_logits, forward,
choose_look, choose_interpret, thought_logits; LanguageSpace: rule_names, rule_available,
operator_ceiling; GeneratePolicy), bin/SentenceLooks.py (Looks._run_compose_loop,
_choose_round, _read_round), bin/Models.py (compose_word, word_step, _output_generate_walk,
_sentence_path_cost), bin/ThoughtClosing.py, bin/ThoughtStream.py, bin/WholePaths.py
(finish, output, operator_count, not_trying), bin/ClauseScope.py.

A question of section 6 not yet answered: build the choice written in section 3, list it
in the report, and go on.

Tests: one for each row of the tables of 3.2 and 3.3, each lesson of 3.6 read until
learned, and the files test/test_item14_one_step.py, test/test_item135_sentence_loop.py,
test/test_item17_looks.py, test/test_reading_curriculum.py moved to the one loop.

Report: results first, in plain words; the measures of 3.7 against main; each choice
taken; each failure with its cause.
~~~
