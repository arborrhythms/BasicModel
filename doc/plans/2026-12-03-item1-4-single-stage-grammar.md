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

Later the same day, on the questions this spec first asked:

"1. Slot querySTM takes: by content (best match to the chooser's state) / by position (the
chooser names one of the eight)
Content. So the sequence builds with a head node (the first node in the list), and as nodes
are inserted, they get an M1 link between entries (making a circular list ).
2. Push on a full stack: every push drops the last item / only querySTM does.
STM needs to be one place. It can be a vine with 8 nodes, or a tree with depth 8. Traversal
is inorder, and new nodes go at the end (and are dropped at depth 8)
3. The copy's .when: the source's / the round it is copied.
The sources. But if there are no clients of it, we should just use the network and teach it
to answer before()/after()
4. Idea to generate from: there is only one
A tree composed of ideas and relations lives at position 0
5. Swap on any pair within a binary operator, no double operator is fine
6. Sentence's end: soft reset clears the stack as today
7. Thought operators limited to eight with an open slot at the root:
NA after move to tree structure

So, the change is, stm is a single rooted tree structure, where the stack form as a vine on
the right side"

And on the readings of those answers:

"1. What is dropped at depth 8: the new node
2. The bound: eight nodes en toto
3. `querySTM` Lets drop this querySTM, a run on the vine followed by the head again is a
circular buffer
4. Where rules act: at the end of the vine, as long as that is theoretically justified
5. The budget: a look keeps 0.45–0.7 GiB until the backward pass? thats way too much. If it
is keeping percepts, it should be limited to keeping a hundred or so (and those should be
by index, because the single percept encoding happens at the open attention pass).
6. A word read against: I do not understand this, are you asking if we should we call
interpret on it? probably not, but I think that is a chooser decision."

And on what a look keeps, and a word read against:

"point 5: have the look keep only references to the percepts in the location that it looks.
That look does not need to be stored: it just sets the activation of cognition (all percepts
and concepts). That would not incur any extra memory. So on every time step, we are
constrained to storing state in STM and the cognitive field activation.

point 6: the word read against can be found in the conceptual field, as can all words: so
there is probably a word read *for* in that field, also, and the chooser can find it (or look
again). That is part of the reason we maintain heterogenous evidence for a word; even if it
is told against by a slightly wrong window size, we will be able to infer it."

And on how far a step reaches back, and what the chooser reads:

"point 5: t-1 is in delayed symbols in the tree, even

point 6: pretty much all chooser operations should be looking at STM and possibly the
activations over symbols."

## 3. The design

### 3.1 One loop, one menu

The loop of `Looks._run_compose_loop` is the only loop of a sentence. At each round the one
chooser gives a score to every operator of `rule_names`, and one is taken:

- `attend`, `done`, the fragments;
- `interpret`;
- every compose rule, binary and unary;
- every thought operator;
- every generate rule, `output` and `name`;
- `next` (3.4).

The three compose rounds after a word, the closing rounds, the one thought episode at the
sentence's end and the generate walk go: each is the loop choosing those operators at the
rounds it likes. The loop ends when `done` is taken or its budget is spent. STOP goes with
the compose rounds; `done` is the one end.

The generate layer (`GeneratePolicy`) goes into the chooser as rows of it, so one network
scores the whole menu. What it reads is the same for every operator: the STM tree and the
activations over symbols (section 6).

### 3.2 What an operator needs

An operator is on a round's menu where what it reads exists. Each need is a comparison on
the row's state, with no host read. There is no other limit: no stage, no order of
operators, no deadline.

| Operator | Needs |
| --- | --- |
| a binary rule | two nodes on the vine |
| a unary rule, `interpret` | one node on the vine |
| swap | a node made by a binary rule, anywhere in the tree |
| `attend` | an occurrence left in the input |
| a thought operator | the nodes it reads: one for a unary, two for a binary; `query` one, its key |
| a generate rule, `output`, `name` | the tree: one node or more |
| `next` | one node in the tree |
| `done` | nothing |

"Words in STM" is read as nodes of the tree, whatever made them: a word read, a look's
concepts, a frame recalled from LTM. So a row with no word read can `attend`, `query`, and
`output` what it found.

A unary rule is not taken straight after its own inverse, as today. The thought operators'
limit at an open slot goes: the tree has no open slot apart from its end.

An operator whose flag in `rule_available` is down is on no menu, as today; the trial runs
with every flag up (`rulesAvailable` of `* *Fragment`).

### 3.3 STM is one tree

STM is one rooted tree for each row, at position 0. It is the only place: there is no
stack beside it and no slot held off it.

- **The vine.** The stack is the right side of the tree. The root is the head node, the
  first entry of the sentence; each entry's right link leads to the entry made after it;
  the end of the vine is the newest. The right link is a relation (M1) between two ideas
  (M0), the same relation `LTM1` keeps between kept ideas (`ideaTransitions`).
- **The circle.** The end's link leads back to the head, so the entries are a circular
  list. A walk along the links from any entry passes every entry and comes round.
- **A push** puts a new node at the end of the vine. The tree holds `stmCapacity` nodes (8)
  in all, those a rule has made counted with the rest. With eight held, a new node is
  dropped: it is not placed, and the round is spent.
- **A binary rule** reads the last two nodes of the vine and leaves one node in their
  place, whose left and right are the two it read. A unary rule replaces the last node by
  one over it. So what a rule makes hangs to the left of the vine, the vine shortens by
  one for each binary rule, and a sentence wholly reduced is one node at the root: its
  idea.
- **Order.** The tree is read inorder. Inorder gives the words in the order they were
  read, whatever rules have been taken.
- **The idea.** There is one idea to generate from: the tree, from its root. Generate
  walks it inorder.
- **Swap** exchanges the left and right of one node made by a binary rule. The node is
  chosen by content: the chooser's state is matched against each such node and the best
  match is taken (a score for each node, as `bind_menu` scores slots today).
- **Resets.** A soft reset at a sentence's end clears the tree, as it clears the stack
  today. A hard reset clears it and the discourse.

Today's `STMChunks` already holds what this needs: a slot's `REFS` name the slots it was
made from, and `STACK` is its place on the stack. The change is that the place is counted
from the head, the newest is at the end, the end links to the head, and nothing is held off
the tree.

### 3.4 Rehearsal, and where rules act

Rehearsal has no operator of its own. The vine with its link from the end to the head is a circular
buffer: a run along the vine followed by the head again is the rehearsal loop. `next` (an
alias of `whole`, one forward step) moves the row's place one link on; at the end it comes
to the head.

Rules act at the end of the vine. The reason is that the end is the only place where a new
node can still join what is there: an entry inside the vine already has the entry after it
on its right, so joining two inside entries would cross a link, and inorder reading would
no longer give the order read. This is the right frontier of a tree built from left to
right, and it is where a shift-reduce parser reduces. `next` moves where the row reads
from, not where it builds.

`.when`: step 0 lists what reads a slot's `.when` today. If nothing does once the vine
holds the order, the field goes, and before and after are taught as questions the network
answers from the links.

### 3.5 Costs and budget

- One budget for the loop: `attentionBudget` (32) until a look keeps little enough for
  more (section 6).
- Each operator taken pays `operatorCost`; taking none pays `MAX_N`; the answer pays its
  error; what is left on the vine beyond one node at `done` pays `compose.load`. All as built.
- Reconstruction is taken at every sentence, as built.

### 3.6 Training

The structure removed is replaced by lessons, in this order, each read until what it
teaches is learned:

1. one word alone, said back (`attend`, `output`, `done`);
2. two words, both read, both said back in order;
3. a word and a rule (a binary rule taken where two items are held);
4. a sentence of the math corpus answered;
5. rehearsal: a sentence answered about its first word, by `next` round the circle.

Each lesson has a supervised answer, so the answer's error is what rewards reading.

### 3.7 What the trial measures

Against `main`, on the same sentences and the same number of them:

- lessons 1 to 4 reached, and the number of readings each took;
- the loss and the reconstruction error on the graded math corpus;
- operators taken a sentence, by operator;
- sentences a second.

## 4. Steps

0. A toy of the tree: the vine and its circle, the push and its drop at eight nodes, a binary
   and a unary rule, swap, inorder reading, `next` round the circle, the two resets, and the
   needs of 3.2, on a hand-written run. In `doc/plans/` beside this file. With it, the
   list of what reads `.when` and `STACK` today.
1. STM as the tree: the vine counted from the head, the link from the end to the head,
   the push that drops the new node at eight, nothing held off the tree; `next`, and swap
   by content. Tests on each bullet of 3.3 and 3.4 and on both resets.
2. The menu: every operator scored at every round by the one chooser; the needs of 3.2;
   the generate rows in the chooser. A test for each row of the table.
3. The loop: the compose rounds, the closing, the thought episode and the generate walk
   removed; the loop's budget; `done` the one end. Generate reads the tree from its root.
   Each row of the brick at its own word (the two places in `bin/Models.py` that give
   every row one word: the numeric models' per-word step and the eager branch of
   `compose_word`).
4. The lessons of 3.6, and the measures of 3.7 written to `doc/benchmarks/`.

## 5. Rules

- Built on a branch, `item1-4-single-stage`; no switch between the two grammars. It is
  merged or left by Alec's word after the measures.
- No operator is held back by a rule other than a need of 3.2.
- No host read inside the loop.
- Every default in `data/model.xml` and `data/model.xsd`; a constant set by hand is a
  power of two.
- No skip, no expected failure, no fixed seed, no loosened tolerance.

## 6. What a step holds

A look refers to the percepts at the place it looks, by index, and sets the activation of
the cognitive field (every percept and every concept). The look itself is not stored. At
each step a row holds two things: its STM tree and the field's activation.

Measured on `main` (2026-12-03), a look keeps 240 to 380 MiB for the backward pass: the
Sigma's values laid over whole tables (524,288 rows of order zero, 58 to 60 thousand
above it) where the look lit 5 to 12 rows, and index arrays and masks over every slot
rebuilt at each look. The percepts themselves are about 1 KB of it. This is repaired
before step 3, and the loop's budget is `attentionBudget` until it is.

A word a look reads against is not marked or passed over. Every word is in the conceptual
field with its evidence for and against; the chooser finds the word read for there, or
looks again.

The step before (T-1) is held as the delayed symbols, in the field and in the tree, so
nothing older than the step is kept beside them: a decision's gradient reaches its own
step, and what came before reaches it as the values the tree and the activation carry.

The chooser reads the STM tree and the activations over symbols, for every operator.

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

Before step 3, the repair of section 6: the Sigma's passes at a look by the lit rows'
indices, the tables' index arrays built once, each look's result exactly equal to today's.

A choice the spec does not make: take the simplest, list it in the report, and go on.

Tests: one for each row of the table of 3.2 and each bullet of 3.3 and 3.4, each lesson of 3.6 read until
learned, and the files test/test_item14_one_step.py, test/test_item135_sentence_loop.py,
test/test_item17_looks.py, test/test_reading_curriculum.py moved to the one loop.

Report: results first, in plain words; the measures of 3.7 against main; each choice
taken; each failure with its cause.
~~~
