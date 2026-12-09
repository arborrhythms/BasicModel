# Item 1.4: `push()` and `interpret()` as operators of the one loop (plan, 2026-12-05)

A plan only. No code is changed by it, and code waits for Alec's review of it
(`doc/plans/handoff/2026-12-04-item1-4-handoff.md`, lines 665 to 666 and 694 to 698: "its
plan is written here before any code, and the work stops at the plan").

How this was made: by reading the hand-off, the two sibling plans of today and the code. No
test was run and no Python that imports the model was run. File and line references are to
the working tree on branch `item1-4-single-stage` over commit `83c0b850c2`, read on
2026-12-05 with the charge for `done` in it, since committed as `ee653410c9`; the numbers
may move by a few lines. Alec's words are in quotation marks and are copied from the hand-off. What is
not in quotation marks is the hand-off's record, the relaying session's reading, or mine, and
each is marked. Where I could not follow a path to its end I say so, here and in section 6.

## 1. What happens today when a look takes a word

### 1.1 The round's choice has no `push` and no look-time `interpret` on it

1. A round of the loop makes one choice (`Looks._choose_round`, `bin/SentenceAttends.py:971-996`;
   `ComposeRounds.choose`, `bin/Attention.py:92-112`;
   `OperationSelectionLayer.choose_look`, `bin/Language.py:7040-7138`). Its actions are:
   0 `attend`, 1 `done`, `2 + k` a fragment, `2 + K + j` compose rule `j` (the binary rules,
   then the unary ones). The round history records `action`, `fragment` and `rule`
   (`bin/Attention.py:49-78`).
2. `attend` can be taken where a live text unit is not yet accepted
   (`bin/SentenceAttends.py:978-979`). A rule is offered where its need holds and the grammar's
   own compose choice could take it (`_offered_rules`, `:942-969`). `done` is as the ruling
   of 2026-12-04 made it (`bin/Attention.py:95-100`).
3. The needs are one table (`bin/Language.py:6551-6558`, `operator_needs`, `:6596-6610`,
   filled in `_configure_menu`, `:11876-11897`): nothing; a word left; one node on the vine;
   two nodes on the vine; a node a binary rule made (`swap`); a node in the tree. `interpret`
   is given "one node on the vine" (`:11887-11888`). There is no `push` in `rule_names`
   (`:11809-11813`), in `ATTEND_OPERATORS` (`:11769`) or in `TREE_OPERATORS` (`:11773`).

### 1.2 `interpret` stands inside the look, as a second choice of the same round

4. A round that looks runs `_read_round` (`bin/SentenceAttends.py:998-1155`): the request, the
   map (`narrow`), and one unit drawn among the row's unread live units
   (`select_occurrence`, `:1045`, `:1092-1098`).
5. Then, in the same round, `_look_interpret_and_spread_core` (`:473-528`):
   - a delimiter is read and not offered to `interpret` (`stands`, `:480`);
   - `interpret` is allowed where the word is known or its score is finite (`:481-482`);
   - `state.chooser.interpret_at_look(state.keys[stream, word], allowed, ...)` decides
     (`:492`; `bin/Language.py:7140-7185`). It is held back by the `interpret` running flag
     (`:7143-7144`) and is offered only where the grammar declares an `interpret` unary
     (`interpret_index`, `:6651-6654`, `:7150`). With `interpretBias` 1, the default
     (`data/model.xml:32`, `data/model.xsd:54`, `bin/Language.py:6676`), it is taken wherever
     it is offered, with `eligible` false and probability one (`:7151-7171`): no score is
     read, and it is no choice a departure can leave. With `interpretBias` 0 the grammar's
     unary scorer chooses between abstaining and applying, the applying logit less
     `operatorCost` (`choose_interpret`, `:7006-7024`). Between 0 and 1 a draw decides which
     of the two a row gets (`:7153-7183`);
   - where it was taken, the word is marked accepted and its key kept
     (`state.record`, `bin/SentenceAttends.py:499`; `bin/Attention.py:134-141`) and its
     occurrences are lowered in the bank's own activity (`lower`, `:500`). A word looked at
     and not interpreted stays unread and can be looked at again.
6. So today `interpret` at a look is not an action of the round's menu. It is a second
   decision inside the round that `attend` (or a fragment) took, and with the default bias
   it is not a decision at all.
7. `interpret` has a second face that the hand-off does not mention. Where a grammar
   declares `S = interpret.forward(S)` (for example `data/XOR_grammar.xml:124`,
   `data/MM_text_fixture.xml:92`), the layer is one of the operation layer's unary rules
   (`bin/Language.py:10643`, `bin/Interpret.py:194-199`), and the round's rule columns are
   every binary and unary compose rule (`:11968-11969`). As I read it, the same `interpret`
   is then also a rule column of the round, needing one node on the vine. Whether the
   grammar's legality pass (`packed_legal`) ever lets a round take it, and what its kernel
   does to the node it reads, I did not follow (the hand-off, line 876: "`interpret` over
   `interpret` is not traced").

### 1.3 Where the word is deposited on the tree

8. In the loop's body the arrival follows the look in the same round:
   `arrive(word, interpreted, state, fragment, *grammar)` (`bin/SentenceAttends.py:680`), which
   is `packed_arrival` (`bin/Models.py:21921-21956`). It perceives and symbolizes the word's
   column of the word slab (`:21927-21933`), sets a fragment's node in its place where one
   was taken (`node_input`, `:21936`; `bin/FragmentRead.py:127-149`), and calls `word_step`
   (`:21762-21835`), which calls the grammar's stage `stage_cs_lang` (`:23038`) with no round.
9. The stage deposits the word (`:23092-23114`): `ShortTermMemory.functional_push_step_masked`
   (`bin/Memory.py:1669-1675`) is `STMChunks.deposit` (`bin/Memory.py:522-545`). A free node
   is taken; the word's value, order, concept row and activation are written; its `STACK` is
   the vine's depth, so it is the new end of the vine; the depth grows by one. It has no
   child and its `OPERATOR` stays -1: a leaf. With the vine at its bound or no place free it
   is dropped (`STMChunks.room`, `bin/Memory.py:143-146`).
10. What the leaf holds: `word_idea`, the word's own concept atoms activated
    (`bin/Models.py:23070-23082`), and the word's concept row (`:23108-23109`). The stage's
    comment says: "Stage one keeps the word. Its object is evaluated only after the read, by
    the same recorded formula used for its extension." (`:23122-23123`). The object's row is
    carried in the payload (`:22907`, `:23067-23069`) and only a flag of it goes to the chunk
    journal (`resolved=object_gate`, `:23125`, `:23157-23158`). So, as I read it, the leaf a
    look's `interpret` deposits today holds the word, not the object. Where and when the
    object is then evaluated I did not follow. This bears on the hand-off's line 679-680
    (section 7).
11. The same call also writes, for the word: its `.where` and `.when` bands (`:23129-23146`),
    the clause scope (`:23155`), the chunk journal (`:23156-23164`), the parse
    (`STMParse.push`, `:23166`), the word's event stamps (`:23167-23170`), the case flow
    (`:23172-23174`), the unary history (`:23208`) and the occupation of the word
    (`:23209-23215`).
12. After the arrival the look's percepts are kept (`STMChunks.hold`,
    `bin/SentenceAttends.py:688-690`; `bin/Memory.py:549-598`): in the word's chunk where the
    word was interpreted (found by its `symbol_where` band, `_held_slot`, `:1209-1218`), else
    in a chunk of kind `LOOK` that is on no vine.
13. One bound I could not resolve: the deposit is refused where the row's held nodes are
    not fewer than `capacity` (`bin/Models.py:23111`), and `capacity` is `int(stm.capacity)`
    (`:22602`), while the comment above it says the word is dropped "With every node of the
    tree held" (`:23092-23093`). If `stm.capacity` is `stmCapacity` (8,
    `data/model.xml:768`) and not the pool (`stmNodes`, 512, `:771`), a tree that keeps
    every operator's node meets this bound after a few words. I did not trace which it is.

### 1.4 What is charged

14. **Turns.** A row can act while `state.limit > rounds.turn`
    (`bin/SentenceAttends.py:977`). The look, its `interpret` and the deposit are one round
    and one turn. A rule is another round.
15. **The path's cost.** `Looks.operators` (`:772-790`) gives the looks of each row (rounds
    whose action is `attend` or a fragment), the `done` that ended it, and the first round's
    probability of `done`. `WholePaths.operator_count` (`bin/WholePaths.py:185-209`) adds:
    the looks, the `done`, the compose applications (`application_count`, from the parse,
    `bin/Models.py:20382`), and the generated outputs; each costs `operatorCost`
    (`application_cost`, `:212-215`; `data/model.xml:28`). `interpret` is not counted, and
    neither is the deposit (`arrival_count` is read only where there is no loop, `:202`).
16. **`done`.** In the working tree `done` is counted in every row (`loop.dones`, `:202`;
    `not_trying` subtracts it before testing for zero, `:227-232`; `operator_ceiling` has one
    more, `bin/Language.py:6534`). This is commit `ee653410c9`; at `83c0b850c2` `done` was not
    counted.
17. **The meters.** `meters_for` charges the winning path's looks to the attention meters
    (`bin/Models.py:21613-21623`). Whether a round that takes a rule is charged to a meter I
    did not follow.

### 1.5 What reads the look's `interpret` today

The hand-off (line 690-692) asks the plan to list these. Found by `grep`:

- The look: `_look_interpret_and_spread` and its core (`bin/SentenceAttends.py:473-552`), and
  the compiled region `regions['look_interpret_and_spread']` (`:895-897`, `:1117-1134`).
- The decision columns of the look history: `action`, `interpreted`, `eligible`,
  `probability`, `alternatives`, `proposal`, `logits`, `biased` (`:601-605`), read by
  `decision_column`, `source_orders` (`:411-424`) and the record after the loop
  (`:758-761`, `record_arrival`, `bin/Models.py:22007-22018`).
- The loop's body: the gate of the arrival (`:680-685`), the row's current word
  (`:694`), the slot the look is held in (`:688`).
- The fork's interpret departure: `interpret_round` in `Looks._replay_options`
  (`:448-470`) and `_round_options` (`:809-814`), in `bin/SentenceCredit.py:10-59` and
  `:100-112`, and in `bin/Models.py:21696-21708` and `:22301-22314`.
- The reading: `Reading.values` and `accepted` (`bin/Attention.py:16-28`), and
  `bin/Assessment.py:289`, `:380`.
- The configuration: `interpretBias` (`data/model.xml:32`, `data/model.xsd:54`,
  `doc/Params.md`).
- "the reading trace's action codes" and "the lessons that supply `interpret`": I found no
  lesson that names `interpret`. A supplied reading names the word each look takes
  (`_supplied_order`, `_supplied`, `:429-445`; `:1035-1037`, `:1090-1091`), and the word is
  then interpreted by the bias. `test/reading_fixtures.py:452-461` replaces
  `choose_interpret` for a test. The trace's action codes I did not trace.
- Tests that name these (by `grep`, 17 files): `test_interpret_bias`, `test_loop_of_looks`,
  `test_item14_one_step`, `test_item135_sentence_loop`, `test_item17_looks`,
  `test_item17_in_order`, `test_item17_tree_attend_trial`, `test_open_attend`,
  `test_native_attention_field`, `test_whole_path_repairs`, `test_assessment`,
  `test_item14_meta_concept`, `test_item55_mechanisms`, `test_explicit_dimensions`, and
  three helper files (`attention_field_gates.py`, `attention_thinking_certificate.py`,
  `postmerge_word_lanes.py`).

## 2. What is said

### 2.1 Alec's words (from the hand-off, exact)

On the menu and the budget (2026-12-05, hand-off lines 625-635): "The mental operations are
basically flat in the sense that any can be chose, but based on the needs/offers that rule
some possibilities out explicitly, only some can be chosen. attend() can be chose by animus
or basic. output() can be chosen even without attending, since there will always be a round
of open attention, per Chapa Chokyi Sengye. So all mental operations count against the
budget, attend() as well as interpret() (the latter being what puts a word in the tree).
But animals might get a push() operator that builds a vine, or we might allow interpret()
for animus, because that is a unitization on Gallistels sense, which would take over some
of MTMs job by creating replayable sequences on a temporary basis for rehersal, just as
calling query() from LTM would be able to replay sequences from cold storage (in
conjunction with intuit(), which now looks like a pump on the recursive loop)."

On the line between Animus and Basic (lines 652-654): "Lets make that the case. The real
line is symbols, not recursion, and those are necessary for language."

On the two operators (lines 667-671): "lets leave push and interpret as separate. push() will
push a word on the stack, and interpret() is a unary that sits above it and selects
object-concept replacement. So animus and basic both get push(), basic gets interpret(), and
the complexity of the grammar increases quite a bit because now interpret() must be added to
the stack before push() for words. Lets provide both and see what solution basic adopts in
the field."

Earlier the same day (lines 672-675): "push() and interpret() vary primarily in that
interpret follows the word→object link. So both can have push. So I wonder if interpret is
really necessary, since the activation tie between word and object renders them isomorphic,
and probably gives them the same connection weights eventually."

On four points put to him: order on the stack, when `interpret()` is offered, a word tied to
several objects, the lessons (lines 703-713):

> "1. The tree is inorder. so we are placing interpret() on the stack as an operator, and
> then we are calling push() to place its result on the stack.
> 2. Interpret need to be on the tree. This highlights an interesting point: we are not doing
> any reductions until a compilation stage, we are just building a WFF. That context will
> probably be useful to the parser/chooser.
> 3. choosing by activation probably makes sense, but the order at that place (as determined
> by the chooser, that has access to the part-of-speech and possibly the order of each word)
> should probably figure in (we can do a simple implementation first and provide more context
> if necessary: hopefully the order will be able to be read from the tree).
> 4. Ah. No, the interpretation should not happen immediately, otherwise we lose the
> linguistic context that the chooser will need for WFF assembly."

On whether the binary rules are placed operator first too (lines 715-723):

> "I am talking about an in-order
> tree traversal, which means the binary node (reducing operator) is placed on the stack
> first. So for SVO, NP1 VP NP2 will be:
> VP NP2 NP1
> applied to the tree as it is executed stage by stage, and we will have:
> VP1 NP2 NP1
> VP2 NP1
> S
> I subscribe to the (true) school of thought that S is just VP."

On reading order against stack order (lines 725-728): "* subject verb object — probably goes
on the vine. * verb object — gets reduced after reading. * subject TransVerb — is left on the
stack, and is swapped (where TransVerb denotes just the head of a subtree, since we are not
reducing the WFF until understanding stage)."

Is a join a separate rule node, or the verb's own node taking the object as its child (lines
731-733): "S is a derivation that combines NP and VP. the head of that little tree is that S
(it doesnt have content of its own, it denotes the state of cognition after the function
application)."

What tells the chooser that subject, TransVerb needs a swap (lines 734-735): "if it gets
applied to the tree in the wrong order, it makes trash and will get a big error."

What differs from today's join and `swap` (lines 735-736): "There is no join, there are just
the derivation rules."

On `done` and the charge (2026-12-04, lines 206-208): "When the thinking process is through,
it should call done(). Forcing that should happen at the last action of a sentence, since
otherwise it would be cheaper not to call it (with the operation penalty)."

On an untaught model that repeats operators, and the order of learning (2026-12-05, lines
847-852): "Babies babble. Repeated unaries are part of the learning process. We expect longer
training, and gradual introduction of the grammar ( negation and ask are not important until
we have a basic understanding). Please store the order in which operations are learned with
the Assessment tool. Tests are allowed to bypass that order if they wish to test specified
operators as a unit test instead of child development."

On the offer (2026-12-04, lines 197-198): "Restricting the grammar to only possible choices
is fine."

On tests and legacy (2026-12-05, lines 770-775): "The three-rounds stuff is removed, dont
preserve its legacy." and "we are test-heavy at this point."

### 2.2 The relaying session's reading (theirs, not his; hand-off lines 738-766)

- The loop builds a well-formed formula and reduces nothing; values are computed when the
  tree is computed, and `TreeEvaluation.evaluate` at `done` is the nearest thing built.
- `interpret()` is taken before the `push()` it stands over: a node with its argument's seat
  open, which the `push()` fills with the word. Nothing is replaced then; the leaf stays the
  word, and the object is selected when the tree is computed, the most active of the word's
  objects first.
- `interpret()` cannot be offered by whether its word has a tie, since the word is not yet
  seen; its need is that a `push()` can follow.
- Words are read left to right and pushed in sentence order. The derivation rules are the
  binary operators as the tree has them now: a rule's node over the two entries it reads. A
  rule reads function then argument; subject, TransVerb is swapped first "with the `swap`
  that exists". A wrong order is taught by the error, not forbidden by a need or a seat.
- S is a verb phrase with no seat open, so "well-formed at `done`" is: no seat open.
- An earlier reading (lines 679-692), that `interpret()` is a unary over an existing leaf
  with operator-first left to item 1.3, is withdrawn by the hand-off itself (lines 696-698).
- Left by them for this plan as questions: how an open seat is held in `STMChunks`; a
  formula with a seat open at `done`; how this meets `TreeRead`; what item 1.3's design
  already fixes; which categories and rules it makes unnecessary.

### 2.3 My reading, where it differs or adds

- "placing interpret() on the stack as an operator, and then ... calling push() to place its
  result on the stack" and "the binary node (reducing operator) is placed on the stack first"
  say the same thing of a unary and of a binary: the operator's node is placed before what it
  takes. The relaying session's sentence "a rule's node over the two entries it reads" is
  today's application (operands first, `STMChunks.apply_choice`, `bin/Memory.py:749-797`) and
  does not match those words. I take operator first for every rule.
- His stack listing "VP NP2 NP1" can be read two ways, and I cannot tell which he means.
  (a) The stack is a flat sequence in prefix order and nothing is linked until the
  compilation stage, which executes it "stage by stage". (b) Each operator's node is linked
  to what fills its seats as it is filled, and the listing is the prefix reading of that
  tree; "TransVerb denotes just the head of a subtree" fits (b), since an entry of the stack
  then stands for a subtree. Section 3 proposes (b) and says what (a) would change. It is
  question 1.
- "subject verb object — probably goes on the vine" I cannot read with confidence. It may
  mean the three stand on the vine as entries until compilation, or that this order is the
  ordinary case for the vine. Question 2.
- "selects object-concept replacement" with answer 4 ("should not happen immediately"): the
  replacement is a selection made at compilation, and the leaf under `interpret` stays the
  word throughout the loop. Section 1.3, item 10, suggests the code already keeps the word on
  the leaf today.
- "Words are read left to right" is not what the code does outside a supplied reading: a
  look is drawn among every unread live unit of the row (`bin/SentenceAttends.py:1045`,
  `:1092-1095`). The order of pushes is the order the looks take, which the chooser learns.

## 3. Proposed design (mine, for Alec's review)

The rule held to: one loop, one round, one menu. `push` and `interpret` are actions of the
round's one choice, scored by the one chooser, held back by a flag and a need, each a turn
of `attentionBudget`. There is no setting that keeps the look's inner `interpret`, and no
host read inside the loop: everything below is a tensor carried through the loop or a field
of the row's STM tree.

### 3.1 `push()`: a looked-at leaf placed on the tree

- **What a look leaves.** A look takes a unit and keeps its percepts in a `LOOK` chunk, as an
  uninterpreted look does today. The look no longer decides anything about the tree. The
  unit it took is the row's *pending* unit, `[B]` long, -1 where none, carried in the loop's
  state beside `slots` (`bin/SentenceAttends.py:625-626`). A later look replaces it. A
  delimiter is read at its look as now and is never pending.
- **What `push` does.** It is today's arrival, moved from "where the look's `interpret` was
  taken" to "where the round's action is `push`": `packed_arrival` for the pending unit
  (section 1.3, items 8 to 11), then the look's percepts written to the leaf's chunk, then
  the unit marked accepted and lowered in the bank, and the pending unit cleared. The
  leaf's value is the word's own. `push` follows no link.
- **Where the leaf goes.** At the innermost open seat where the tree has one (3.3), else at
  the end of the vine as `STMChunks.deposit` places it now.
- **Its need.** A pending unit and room (`STMChunks.room`, or an open seat). One more column
  of the needs table (`NEED_PENDING`); the table's width is a count of kinds, not a
  hand-set constant.
- **Who has it.** Every model, as `next` is every model's (`TREE_OPERATORS`,
  `bin/Language.py:11773`): Alec gives `push()` to Animus and Basic alike. Its action number
  is after the rules (`2 + K + C`), so no existing action number moves.
- **A look with no `push`.** The unit stays unread and can be looked at again, as a word
  looked at and not interpreted does today; its `LOOK` chunk stays, on no vine ("attention
  without interpret", hand-off line 106-107). Question 3.
- **No reduction.** `push` computes nothing. With `interpret` and the rules placed as in
  3.2 and 3.3, a round of the loop only adds a node to the formula: "we are just building a
  WFF".

### 3.2 `interpret()`: applied, then pushed

- **What it does in the loop.** It places one node on the tree whose `OPERATOR` is
  `interpret`'s concept and whose one seat is open. The `push` that follows fills the seat
  with the word. Nothing is replaced: in prefix order the tree reads `interpret`, then the
  word, which is the "linguistic context that the chooser will need for WFF assembly".
- **What it does at compilation.** Its node's value is the object the word is tied to,
  selected then. First implementation ("we can do a simple implementation first"): the
  selection the code already has, `InterpretLayer.denoted_ids`
  (`bin/Interpret.py:292-306`), which takes the object with the highest expectation among a
  word's objects and returns the word itself where it has none. "the order at that place"
  is not used in the first implementation; `TreeRead` already shows the chooser each node's
  place under its parent and on the vine (`bin/TreeRead.py:30-33`), which is where it would
  be read from.
- **Over a word with no tie, or a leaf that is not a word.** The node's value is its child's
  value: the leaf stands as itself. The code says this of a word today
  (`InterpretLayer.no_object`, `bin/Interpret.py:222-224`: "read, it stands for itself"). The
  sibling plan on non-text looks proposes the same for a thing (its section 4.4). Question 7.
- **Its need.** Room for a node. It cannot read whether its word has a tie. It may be taken
  before the look that finds the word or after it (`attend`, `interpret`, `push`, or
  `interpret`, `attend`, `push`); the need does not tell these apart. Question 4.
- **Who has it.** A grammar that declares the `interpret` rule, as now (`interpret_index`).
  An Animus grammar does not declare it and so is not offered it; no flag or switch of its
  own is needed. Its place on the menu is the unary rule column it already has (section 1.2,
  item 7), so the one `interpret` left is the round's.
- **Not forced.** Nothing makes a row take `interpret` before a `push`: "Lets provide both
  and see what solution basic adopts in the field."

### 3.3 The tree: an operator with a seat open, and the derivation rules

- **How an open seat is held.** No new field. An operator's node is placed with `OPERATOR`
  set and `CHILDREN` (-1, -1). A seat is open where the node has fewer children than its
  operator takes; the count each operator takes is already a table for the chooser's read
  (`TreeRead.seat_tables`, `bin/TreeRead.py:37-50`), and `TreeRead` already reads "arguments
  taken, had and open" (`:30-33`, hand-off line 136). The innermost open seat of a row is
  the first seat open of the last node, in prefix order (`STMChunks.prefix`,
  `bin/Memory.py:246-290`), that has one.
- **Placing.** A node placed (an operator's, or a pushed leaf) goes to the innermost open
  seat; with none open it is a new entry at the end of the vine. This is proposal (b) of 2.3.
- **What changes in `STMChunks`.** `inorder` must not read an operator with no child as a
  leaf (`leaf = held & (left < 0)`, `:203`). `held`, `parents`, `vine`, `links` and `prefix`
  read `STACK` and `CHILDREN` and need nothing. `apply_choice` (`:749-843`) no longer reads
  the last two entries of the vine: it places the rule's node.
- **The derivation rules.** "There is no join, there are just the derivation rules": every
  binary and unary compose rule of the grammar is placed operator first, as `interpret` is,
  and its node has no content of its own during the loop ("it doesnt have content of its
  own"). A rule's need becomes room for its node, in place of one or two entries on the
  vine. I name no rule here: which of the grammar's rules derives S from NP and VP is the
  grammar's (item 1.3's), and I did not read it.
- **`swap`.** Kept as the tree has it: it exchanges the left and right of one binary node
  (`bin/Memory.py:838-842`), and its need is a binary node with both seats filled. Under
  (b) this is the swap of "subject TransVerb": see the second case below. Question 5.
- **The order cases.** A rule reads function then argument, so its first seat is the
  function's.
  1. *verb object* ("gets reduced after reading"): rule, `push` verb, `push` object. The
     seats fill in reading order. Nothing more is needed; the value is computed at
     compilation.
  2. *subject TransVerb* ("is left on the stack, and is swapped"): rule R, `push` subject
     (R's first seat), then the verb phrase (a rule's node with its own seats, R's second
     seat). R now holds the argument first. `swap` on R exchanges its sides. TransVerb is
     the head of the subtree in R's second seat.
  3. *subject verb object* ("probably goes on the vine"): as case 2 with the object pushed
     into the verb phrase's second seat: R(subject, V(verb, object)), then `swap` on R,
     which reads in prefix order as his "VP NP2 NP1". This is my reading of his example and
     may not be his (question 2).
- **Under reading (a) instead.** Nothing is linked in the loop; every placement is a new
  vine entry; `swap` exchanges the last two entries; compilation links by the operators'
  counts and then computes. The vine's bound (`stmCapacity`, 8) would then bound the count
  of nodes of a sentence and would have to become the pool's. I do not propose it, for that
  reason and because `TreeRead` and `prefix` are built on linked nodes.

### 3.4 The compilation stage

- At `done`, and nowhere in the loop, the tree is computed from the leaves up by
  `TreeEvaluation.evaluate` (`bin/TreeEvaluation.py:40-60`), which exists and which nothing
  reads yet (hand-off lines 128-132). `interpret` joins its kernels. A rule stops storing a
  value on its node at application (`choice.candidate`, `bin/Memory.py:801`).
- `bind` and `compound` keep a stored value today because neither is a function of its
  children (`bin/TreeEvaluation.py:10-13`). What they do when nothing is computed in the
  loop is question 9.
- The chooser in the loop then reads structure and leaves: `TreeRead`'s rows, and the
  tree's read (`round_key`, `bin/SentenceAttends.py:992`), in which a rule's node has no value
  yet. This is by design ("That context will probably be useful to the parser/chooser").

### 3.5 What a wrong order costs

"if it gets applied to the tree in the wrong order, it makes trash and will get a big error."
Proposed: no need, seat or mask forbids a wrong order, and no new cost is added for it.
A formula with a seat still open at `done`, or with an argument where the function belongs,
or with more than one entry left on the vine, is computed as it stands: an open seat gives
its node no value, and the answer read from the field at `done` is wrong, which the
existing costs (the answer, the reconstruction) charge. Whether that error is in fact big
enough to teach the order is a measure to take once built, not something I can show by
reading. Whether an explicit cost for a formula not well formed at `done` is wanted is
question 6.

### 3.6 The charge

- **Turns.** Every action of a round is one turn of the row's limit, `push` and `interpret`
  among them. A word that cost one turn (the look) costs two (`attend`, `push`) or three
  (`attend`, `interpret`, `push`).
- **The path's cost.** Proposed: one `operatorCost` for each round a row takes, whatever its
  action, `done` included. `Looks.operators` gives the count of rounds taken;
  `operator_count` adds it and, where a loop exists, no longer adds `application_count`
  (each rule taken is already a round). This charges `push` and `interpret` with no entry of
  their own, and it charges a rule a round took that applied nothing, which today is not
  charged. Question 8.
- **`done`.** Charged on every path, as the working tree now does. Because every row pays
  it, it moves every path's cost by the same `operatorCost` and tells no path from another;
  `not_trying` subtracts it before it tests for a path that took nothing.
- **In the choice.** No operator pays a cost in the round's scores today ("none pays a
  cost: the choice is the scorer's alone", `bin/Language.py:7051-7052`). `push` and
  `interpret` follow that; the logit cost inside `choose_interpret` goes with it.
- **The budget's size.** No new constant. But `attentionBudget` is 32
  (`data/model.xml:129`), and by my count from reading, not measured, the chart's longest
  sentence ("This is Felix and that is Ciao here.", nine words) needs more than 32 turns
  once each word costs three and each delimiter still costs a look. If the default must
  grow, the next power of two is 64, set in `data/model.xml` and `data/model.xsd`.
  Question 10.
- **MAX_O.** `operator_ceiling` is `max(rounds, words) + 1 + trips`
  (`bin/Language.py:6521-6534`). Every operator is a round, so it stands.

### 3.7 The stored order of learning

The order is the chart's `opens` (`data/lessons/age-chart.json`), read by
`Assessment.operator_order` (`bin/Assessment.py:545-558`). Today: age 1.0 opens `output` and
`surface`; 1.5 opens `interpret` and `name`; 1.75 opens `bind`, `verb`, `swap`, `compound`.
`attend` runs from the start and `begin_echo_lesson` raises `done` (`:528-542`).

Today no word reaches the tree before `interpret` runs (`bin/Language.py:7143-7144`), so
before age 1.5 the tree is empty and the echo of age 1.0 is answered from the looks' slots.

Proposed: the 1.5 row becomes `"opens": ["push", "interpret", "name"]`. Nothing reaches the
tree before 1.5, as now; `push` and `interpret` open together, so that which of the two
Basic takes over a word is seen in the field, as Alec asked; the derivation rules open
after both, at 1.75 and later, unchanged. Every operator but `attend`, `done`, the fragments
and the delimiters is opened by one row (hand-off lines 853-854), and `push` then has its
row. The alternative, `push` from the start beside `attend` because Animus has it too, is
question 11. The default `rulesAvailable` stays `* -done`, which includes `push`; as the
hand-off notes (lines 859-862), the order acts on no training run until the education's
configuration starts with fewer operators.

### 3.8 Where this meets the sibling plans

- `2026-12-05-item1-4-look-on-non-text.md` (4.3, 4.4): a look on a thing leaves its `LOOK`
  chunk and the index of the unit taken, which is this plan's pending unit; `push` over it
  places a leaf whose value is the unit's concept, by the same operator.
- `2026-12-05-item1-4-loop-for-non-sentence-input.md` (question 6): for text read by a
  grammar with no `interpret`, every look's leaf is kept today. Under this plan a leaf is on
  the tree only by `push`, in every grammar.

## 4. Order of steps

Each step is one commit that leaves the suite passing, with no skipped or xfail test, no
fixed seed and no loosened tolerance. "Equal" means the hand-off's equality check (lines
514-517): the canonical lesson and the ladder, eager and compiled, every tensor saved on the
commit before and after, `member_cut` aside. After each step the hand-off's set ("Picking
this up") is run. Which assertions of a file move I could not tell by reading unless I say
so; each is to be found by running the file after its step and listed in the hand-off.

**Step 0 (another session's).** The charge for `done` in the working tree is committed. This
plan starts from it.

**Step 1. The path's cost counts rounds.** `LoopOperators` carries the rounds each row took;
`operator_count` adds them and drops `application_count` where a loop exists (3.6).
- Results: equal, but for a path on which a round took a rule that applied nothing (a
  replayed rule the tree could not take, hand-off lines 245-249), which now pays for it.
- Tests that change: `test_item14_not_trying` (b, c: the fields of `LoopOperators`).
- New tests: none.

**Step 2. `push` splits from the look.** The pending unit is carried; `push` is on the menu
with its need; the arrival runs where the round's action is `push`; the look decides
nothing about the tree. Removed in the same commit, with nothing kept behind a default:
`interpret_at_look`, `choose_interpret`, `interpretBias` (`data/model.xml`,
`data/model.xsd`, `doc/Params.md`), the `interpreted` and `biased` decision columns and the
compiled region's interpret half. Where a grammar declares `interpret` it stays, for this
step, the unary rule column it already is.
- Results: change by design. A word costs one more round; a trace's columns shift; an
  untaught row may leave words unpushed. With the rounds supplied as look, `push`, look,
  `push`, the tree and the field at `done` should be equal to the commit before with the
  same looks supplied; that is the check of this step, on the canonical lesson.
- Tests that change: the fixtures that supply rounds (`reading_fixtures.take_no_rule`,
  `take_offered_rules`) name `push` after each look that takes a word, and with them the
  files that use them (`test_loop_of_looks`, `test_item14_one_step`,
  `test_item14_unit_delay`, `test_item14_attend_reads_the_stack`, `test_sentence_journal`,
  `test_item12_optimization`); `test_item14_loop_takes_rules` (the actions of the choice);
  `test_item14_one_menu` and `test_item14_operator_writes` (one more operator and its
  declared writes, the STM tree and the activation); `test_item135_sentence_loop`,
  `test_item17_looks`, `test_item17_in_order`, `test_open_attend`, `test_assessment` and the
  other files of 1.5 where they read `interpreted`.
- Tests removed: `test_interpret_bias.py` (it exists for the bias).
- New tests (two): a look and then `push` leave one leaf at the end of the vine holding the
  word's value, with the look's percepts in its chunk; a look with no `push` leaves the
  vine as it was, a `LOOK` chunk, and the unit unread.

**Step 3. The fork's interpret departure goes.** After step 2 no look has an interpret
choice, so `interpret_round` can never be drawn. `interpret_round` is removed from
`SentenceCredit`, `Looks._replay_options`, `Looks._round_options` and the two places in
`bin/Models.py`; a departure at a `push` or an `interpret` is the round's own
(`close_round`), as a rule's is.
- Results: equal.
- Tests removed or changed: `test_loop_of_looks::test_10_interpret_departure_keeps_the_focus_that_reached_its_word`
  (restated as a departure at the round that took `push`, or removed if
  `test_item14_loop_takes_rules` already states it); and the other files that name
  `interpret_round` (by `grep`: `test_whole_path_repairs`, `test_item14_one_step`,
  `test_item55_mechanisms`, `attention_field_gates.py`).
- New tests: none.

**Step 4. A seat can be open; `interpret` is placed before its `push`.** `STMChunks` gains
the placing of an operator's node with its seat open and the filling of the innermost open
seat (3.3); `inorder` reads no childless operator as a leaf; `interpret`'s need is room;
`interpret` taken by a round places its node and computes nothing.
- Results: change by design in grammars that declare `interpret`; equal in grammars that do
  not, since no node with an open seat can then exist.
- Tests that change: `test_item14_stm_tree`, `test_item14_tree_read` (a pending operator is
  now reachable from the loop), `test_item14_one_menu` (the need),
  `test_item14_operator_writes` (`interpret` writes the STM tree alone).
- New tests (two): `interpret` then `push` gives a node whose operator is `interpret` and
  whose left is the leaf, read in prefix order as `interpret`, word, the leaf's value the
  word's own; a `push` with no seat open lands at the end of the vine.

**Step 5. `interpret` is computed at compilation.** `TreeEvaluation` has a kernel for
`interpret` (the selection of 3.2), and the field at `done` reads the computed tree for it.
- Results: change by design where a word under `interpret` has a stated tie.
- Tests that change: `test_item14_tree_evaluation`; the lessons that answer by an object
  (`test_item18_expect`, the "Felix" cases of `test_assessment`), to be found by running.
- New test (one): for a word with a stated tie the computed value of the `interpret` node is
  the object's, for a word with none it is the word's, and the tree's leaf is the word in
  both.
- With it, the first of the measures the hand-off asks for (lines 687-689) can be taken:
  how often a taught Basic takes `interpret` over a pushed word, and whether the computed
  tree differs with and without it. Written to `doc/benchmarks/`, no code in `bin/`.

**Step 6. The age chart.** `push` joins the `opens` of the 1.5 row (3.7).
- Results: equal for a run with the default `rulesAvailable`.
- Tests that change: `test_assessment` where it states the order.
- New tests: none.

**Step 7. The derivation rules are placed operator first.** `apply_choice` places a rule's
node with its seats open; a rule's need is room; `swap` needs a binary node with both seats
filled. I cannot plan this step in detail from reading. A compose round today also writes
the clause scope, the chunk journal, the case flow, the occupation flow, the provenance of
wholes and the parse pairs from the two operands the rule read (hand-off lines 467-473), and
the grammar's legality pass (`packed_legal`) reads references and cases of those operands.
With the operator placed first the operands are not there when the rule is taken. Each of
those structures is already on the hand-off's list to be retired "one structure at a time,
each with a test that its purpose is met from STM, MTM, LTM or a space" (lines 115-120), and
this step is, I think, that retirement and not one commit. It needs its own plan after
Alec's answers to questions 1, 2, 5 and 12, and it is where this work meets item 1.3's.
- Results: change by design.
- Tests: the set of "Picking this up" in large part; not listed here.

**Step 8. Nothing is computed in the loop.** A rule stores no value at application; the tree
is computed at `done` (3.4). Waits on step 7 and on question 9.
- Results: change by design.
- Tests that change: `test_item14_tree_evaluation` (today it checks `evaluate` equal to the
  stored values, which are then gone; it is restated on the leaves and removed where it only
  compares the two).

Docs with the code, at the step that makes each untrue: `doc/Params.md` (`interpretBias`),
`doc/Training.md`, the comment on `rulesAvailable` in `data/model.xml:627-639`, the
docstrings of `choose_look` and `operator_needs`, `doc/ModelAge.md` where it names the
operators of an age.

Steps 1 to 6 do not need item 1.3. Steps 7 and 8 do.

## 4a. A design note from Alec after this plan was written (2026-12-05)

It bears on the compilation stage (steps 5 and 8) and on `output`. Nothing is built from
it. His words:

> "Before we were building the tree by writing operators and push()ing words that we
> found. The execution of that WFF is thought, pop()ing words in order. That will reduce the
> tree to an M0 or M1. So if words happen as that pushing and popping (which makes it a FIFO
> instead of a stack), perhaps we can model output() as something that does a pop(), but that
> executes it on the output network rather than the thought network."

The relaying session's reading, not his words:
- Reading builds the formula (operators placed, words pushed). Thought is its execution:
  the formula is taken from the front in the order it was written and applied stage by
  stage (his earlier VP1 NP2 NP1, then VP2 NP1, then S), ending in one idea (M0) or one
  relation (M1).
- `output()` is the same taking-from-the-front, run through the output network (the
  operator's generate form, which item 1.3 gives each operator beside its compose form)
  in place of the thought network. So output is not a separate walk over a finished
  field; it is a pop that emits.
- Because the order out is the order in, pushing words and then outputting says them back
  in order: the echo lesson is the smallest test of it.

Questions for Alec that this raises, none decided:
- (a) Does one `output()` take one element (one terminal emitted and one operator charged,
  as the generate `output` action of the output walk emits one terminal today,
  `bin/Generative.py:780`), or the whole formula?
- (b) Does an output pop consume what it takes, so that what is said is no longer there to
  be thought, or does it read without removing?
- (c) After thought has reduced the formula to one M0 or M1, what does an output pop emit
  from it: the generate forms unfolding it into a sequence?
- (d) Execution strictly from the front needs the result of a stage put back at the front
  (VP2 in his example), which is a stack at the front of a queue. How would `STMChunks`
  hold that with nodes and seats as now, given his ruling that the tree stays unreduced
  until the understanding stage?
- (e) How does this meet `TreeEvaluation.evaluate`, which computes every node at once from
  the leaves up, and the existing output walk and thought rule (`output.thought`), each of
  which it would replace or become?

His hypothesis, the same day, not a requirement: "My guess is that the architecture will
learn to differentiate actions from thoughts, and route them accordingly." That is, as the
relaying session reads it, nothing in the design tells the chooser which pops go to the
output network and which to the thought network; it is expected to learn the routing.

A measure to take when this is built: for a taught model, how many pops of a sentence go
to each network, on which kinds of node, and whether that settles with teaching.

Two further notes from him the same day. The second is tentative (his "might") and, if
it stands, revises his ruling on the forced output's extra cost recorded in step 7 of
`doc/plans/2026-12-05-item1-4-loop-for-non-sentence-input.md`; that ruling is under
revision, not withdrawn. His words:

> "So if we have a pop() to think and an output() to act, we should have a drop() just to
> do nothing (any forced output on that would be zeros). It might be better not to have a
> cost for output, and let the network learn that calling output reduces error. Because
> output should be optional; meditation, for example, should reward observation without
> output."

The relaying session's reading, not his words:
- Three ways to take the front of the formula: `pop()` runs it on the thought network,
  `output()` on the output network, `drop()` discards it and does nothing with it.
- Silence is then something a row does, by dropping: a row that has dropped everything has
  nothing left, and the forced output at its end emits zeros, in the output layer. A
  lesson whose right answer is no output (his meditation: observation rewarded, nothing
  emitted) is answered correctly that way. Output is optional by `drop()`, while the
  forced final output stays as the place the error enters.
- No operator cost on `output()`: whether to emit is taught by the answer's error (now
  weighted above the most the operations can cost, `WholePaths.answer_part`), not by a
  charge. This would also withdraw the extra cost on a forced output.

Questions for Alec that these raise, none decided:
- (f) Does `output()` take a turn of the budget though it pays no cost?
- (g) Is `drop()` charged as other operators are?
- (h) Does the forced output at a row's end emit one element, or everything left in
  order? If everything, an echo needs no chosen `output()`: push, push, push, `done`.
- (i) With no cost on output, what bounds a row that emits more than is wanted: only the
  answer's error and the turns?
- (j) What is the target of a meditation lesson in the data: an empty answer supplied, as
  distinct from no answer supplied, which today means the output never runs
  (`WholePaths.output`)?

## 5. Open questions for Alec

1. During the loop, is an operator's node linked to what fills its seats as each is pushed
   (proposed), or is the stack a flat sequence in prefix order that is linked only at the
   compilation stage?
2. In "subject verb object — probably goes on the vine", do the three stand on the vine as
   separate entries until compilation, or is the tree R(subject, V(verb, object)) with a
   `swap` on R what you mean?
3. A look that is not followed by `push`: does its word stay unread and open to a later look
   (proposed), or is it spent?
4. May `interpret()` be taken either before or after the look that finds its word, so long
   as it is before the `push` (proposed), or only in one of those orders?
5. Is the swap of "subject TransVerb" the `swap` the tree has now, which exchanges the two
   children of one binary node (proposed), or an exchange of the last two entries of the
   vine?
6. For a formula not well formed at `done` (a seat open, or more than one entry on the
   vine): is the ordinary error of a wrong answer the whole cost (proposed), or do you want
   an explicit cost?
7. `interpret()` over a word with no tie, over a leaf that is not a word, and over another
   `interpret()`: does its node give its child's value unchanged (proposed)?
8. Is the path's cost one `operatorCost` for each round taken, whether or not the round's
   operator applied (proposed)?
9. `bind` and `compound` are not functions of their children. Do they still take their
   referent and cases when they are placed, or at compilation?
10. A word now costs two or three turns where it cost one. Should `attentionBudget`'s
    default rise from 32 to 64, or stay, with longer sentences taught later?
11. Does `push` open at age 1.5 with `interpret` (proposed, so that nothing reaches the tree
    before 1.5, as now), or from the start beside `attend`, since Animus has it?
12. Which rule of the grammar is the derivation that makes S from NP and VP, and is that
    grammar item 1.3's to supply before step 7?
13. Are rounds that take a rule, `push` or `interpret` charged to the attention meters as
    looks are, or is the meter for looks alone?
14. Is the compilation stage only at `done`, or can the row ask for it earlier (an operator
    that computes the tree so far)?
15. Removing `interpretBias` means a lesson that supplies a reading must also supply each
    `push`, and an untaught row may read words and push none. Is that acceptable as
    babbling?

## 5a. Alec's answers (2026-12-06), in his words

Given directly, with a pointer to `doc/ModelLoop.md` ("there is some work in ModelLoop.md related
to operators") and: "Important renames: output → act(), think(), probably some others".
Questions 3, 8, 10, 11 and 15 were settled by his earlier rulings and are built (a look with
no `push` leaves its word unread; one cost a round; `attentionBudget` 64; `push` opens in the
first row; the loop forces no `push`).

- **4** (may `interpret()` come before or after the look that finds its word): "Attend has
  to narrow the perceptual field enough that interpret() applies to a single word. Otherwise
  interpret() my interpret the wrong word (i.e. the most active in the attended field of
  ~100 percepts)."
- **6** (a formula not well formed at `done`): "I don't understand what you mean by whole
  cost. but we don't need to start penalizing mental operations until they get the right
  answer."
- **7** (`interpret()` over a word with no tie, a leaf that is not a word, or another
  `interpret()` gives its child's value unchanged): "yes."
- **1** (is an operator's node linked to what fills its seats as each is pushed): "I dont
  know what it means to be linked as each is pushed, but the WFF is not compiled/reduce
  until the end."
- **2** (subject, verb, object on the vine as separate entries until compilation): "yes, and
  they are words still: an interpret node sits above each, uncompiled."
- **5** (which swap): "the existing swap."
- **9** (`bind` and `compound` are not functions of their children): "They should be, even
  though bind is priimarily called for its side effects"
- **12** (the rule that makes S from NP and VP): "We ought to have S → NP VP, which is
  allowing VP to select() and then calling process after thinking() the NP. This work
  happens in 1.3, we dont need to worry about grammar too much, but check select() and
  process() in RunLoop to get an idea."
- **13** (which rounds the attention meters charge): "all operators are metered."
- **14** (compilation only at `done`): "done(), unless you see some benefit to that partial
  compilation."
- **(a)** "act() (replaces output) takes one element, but it may take one element multiple
  times. It pops the right branch of the STM tree, where pushes happen."
- **(b)** "It is removed after being read by act()"
- **(c)** "STM may still hold a tree, as when the start state for the grammar is relative:
  S1 R S2 but since we are doing inorder traversal on a FIFO (starting with the root), it
  is the root that is drop()ped, not the TOS (right branch) where things get pushed."
- **(d)** "We are getting rid of STM chinks, this should all be done with relations and
  ideas. You are welcome to do that, I thought it was done by 1.2 So some M1 and M0 will
  remain in STM, with a single root."
- **(e)** "I think this is answered by the last question."
- **(f)** "all operators do. But again, we don't need to penalize the answer's complexity
  until we get the answer correct, and even then it should be a light penalty."
- **(g)** "Sure."
- **(h)** "It will attempt to compile the WFF, remember the head to LTM, and then call act()
  (which will route to the right modality by .where)"
- **(i)** "only the answer's error and the turns."
- **(j)** "I think we decided that act() should be called if it has not been called within
  the loop, along with the error for doing so, so that the error for all zeros output is
  felt by the network."

What I take from them, mine and not his words, to be corrected where wrong:

- Step 4 can be built: `interpret` is placed as a node above a word, uncompiled; over
  anything else it gives its child's value unchanged. His answer to 4 is a condition on the
  look and not an order: `interpret` is to apply to one word, so it is taken where the look's
  buffer holds one unit (the look has narrowed to it), which is after the look and before
  the `push`. Whether it may also be taken before the look is not said.
- No cost is added for a formula not well formed at `done`. The operators' costs are not to
  weigh until the answer is right, and lightly then: today each round pays `operatorCost`
  from the first sentence (step 1). That is a change to make, and how "right" is read (the
  answer's error under a bound, per sentence or per lesson) is a question for him.
- Every round is charged to the attention meters (13), where today only a look is.
- Compilation stays at `done` (14); nothing partial is built.
- `output` is renamed `act`; `think` is named in `doc/ModelLoop.md`. `act` takes one element
  from the right branch (where pushes go) and removes it; `drop` removes the root. The
  forced close compiles the formula, remembers its head to LTM and calls `act`; where no
  `act` was called in the loop it is called then and its error is felt.
- (d) is the large one: STM's tree is to be held as relations and ideas (M1 and M0) with one
  root, and `STMChunks` goes. He thought item 1.2 had done it; it has not (`Memory.STMChunks`
  is the tree's store on `main`). It needs its own plan.
- `doc/ModelLoop.md` at `a06bba92a9` has `process` and no `select`.

## 5b. Alec's second round of answers (2026-12-06), in his words

To my reading of his answer 4 (that `interpret` is taken after the look and before the
`push`, over the unit the look took):

> interpret() is a unary in the tree, above whatever was push()ed after attend()ing. so it
> operates on the node below it, not on the attended field (please don't call it the looks
> buffer any more, and try to say attend instead of look in general, since attend also
> covers non-visual modalities).

On costs (today every round pays `operatorCost` from the first sentence):

> A model flag "minimalWFF" turn on operator cost, and that is done by tests that are
> already getting the correct answer.

On "every round is charged to the attention meters":

> I dont know what you mean by attention meters. but attending() can train expectation in
> detail, and acting() can train output in detail, and both can do so multiple times by
> adding to teh graph.

On compilation staying at `done`: "Good."

On `act` being called with its error where the loop never called it:

> I think is replaced by my comment two bullets above; we ought to be able to train any
> attend() or act()

On STM without chunks needing its own plan:

> OK. I recommend that work be done in 1.2, it seems somewhat orthogonal to 1.3 which is
> mostly about operators.

On `select`: "see the 1.4 at origin, please merge with main" (`origin/item1-4` at
`32f23fadec` adds `select` to `doc/ModelLoop.md`; merged into `main` at `d322d39848`).

What these change in this plan:

- **Section 3.3's open seat is withdrawn.** `interpret` is not placed before the `push`
  with a seat open. It is a unary node made above the node the `push` left, as the unary
  rules are, and it reads that node, not what `attend` holds. The order of a word's rounds
  is `attend`, `push`, `interpret`. What is left of step 4 is that the node stays
  uncompiled until `done` (step 5).
- **`minimalWFF`** (`architecture.minimalWFF`, default off) is the switch on C(O):
  `Language.charged_operator_cost` is `operatorCost` with it on and zero with it off, at a
  choice and in a path's cost. MAX_N is read from `operatorCost` either way.
- **Each `attend` and each `act` is trained where it is taken.** Each `attend` trains
  expectation and each `act` trains output, as often as the loop takes them. My reading:
  this replaces answer (j), so no `act` is added only for its error to be felt; the
  forced close still calls `act` (answer h).
- **The meters.** By "attention meters" I meant `model._attention_meters`, the counters of
  work done (`counts['look']`). That is bookkeeping, not a charge; nothing is to be built
  from that bullet.
- **Naming.** `attend` for "look", and "the attended field" for "the looks' buffer", in
  what is written from here on. The code's names (`AttendBuffer`, `Looks`, `choose_look`)
  are not yet renamed.
- **STM without chunks** is item 1.2's work, on Alec's recommendation.

## 5c. Alec on `act`, `drop`, `next` and the forced close (2026-12-06), in his words

> output → act is a rename, and operates on root. drop removing the root, and the forced
> close, seem easy (compile, remember the head to LTM, call act).
> That does not change behavior significantly across the output path and its tests.
>
> The reason next ( which was push(drop), incorrectly written as push(pop) ) was added was
> to engage in serial behavior, like drumming. I am open to other ways to implement that in
> a tree, but push(drop) following an act() on the root node of a vine in STM seemed like
> the best idea.

What this changes: `act` reads the root of the STM tree. This replaces answer (a) of
section 5a, where it popped the right branch. `drop` removes the root. `next` is
`push(drop)`: the root is taken off and pushed again at the end of the vine, so that an
`act` on the root, then `next`, then `act`, plays a vine in order.

## 5d. Alec on `interpret` as two operations (2026-12-06), in his words

`doc/ModelLoop.md` lists `interpret` twice (the inverse of `symbolize`, and sign to referent).
Asked whether they are one operation, he wrote:

> if we have a word-concept, and we want to find its object-concept, I think the right move
> (assuming that it has a pass-through symbol, at least) is to call symbolize (to find the
> containing symbol) then call interpret (to find the right concept, which is the *other*
> one than the one we were coming from).
>
> So we can turn the old: naming and interpret to the two operations:
> interpret(symbolize(X))
>
> And be in-model with the book The Whole Part.

My reading, not his words: the word-concept and the object-concept are both read by one
symbol. `symbolize` goes from either to that symbol; `interpret` goes from the symbol to the
concept that is not the one it came from. From a word this gives its object (the old
`interpret`); from an object it gives its word (the old `name`).

Asked where to build it, he wrote: "thats a simple enough change that you should build it
here." And of the book: "That book is in the /doc folder in an epub"
(`doc/background/theWholePart.epub`). Its section 3.7.6 has symbolization go from a concept
to a symbol ("Symbolization creates symbols in symbolic space from concepts in conceptual
space") and 3.7.5 has interpretation go from a symbol to a concept ("Interpretation
activates concepts in conceptual space from symbols in symbolic space").

### What was built from it

- The store. `InterpretLayer.symbolize(concept)` gives a `Symbol`: the concept and the
  concepts tied to it, each reading the other through its column (a word's objects, an
  object's words). `InterpretLayer.interpret(symbol)` gives the one that is not the source:
  a word's expected object, an object's word. A concept tied to none is alone in its symbol
  and stands for itself. `forward` (a word's object) and `reverse` (an object's word) are
  each this one call.
- The loop. `symbolize` is a unary rule of the compose grammars, offered above a word the
  tree holds; its node holds what is under it (the symbol is the concept's pass-through).
  `interpret` is offered above a `symbolize` and nowhere else
  (`ClauseScope.SYMBOLIZED_LEAF`). Until its `interpret`, the word is a literal to every
  other rule. `interpret` stays uncompiled until `done`.
- The walk. The `name` operator is removed. A grammar that declares the generate rules of
  both has two actions: `symbolize` on an object that has a word, which puts the object's
  symbol on the stack (a second address of the same reference), and `interpret` on a
  symbol, which puts the word there. An object is not said until both are taken.
- The age chart opens `symbolize` and `interpret` together at 1.5, where it opened
  `interpret` and `name`.

My decisions, not his words: a symbol is represented by the concepts tied through it and
has no row of its own; where interpretation is forced at admission (`mandatory`), both are
implied, as `interpret` alone was; a generation lesson names the walk's steps from the
root down, `['symbolize', ['interpret', 0]]`; `doc/ModelLoop.md`'s System2 entries for
`interpret` and `name` were replaced by one entry for `interpret(symbolize(X))`.

## 5e. Alec on the tree's order (2026-12-06), in his words

> Root first, then left, then right. That's preorder, right? Please correct that if it
> occurs in the doc as inorder, we need preorder for the compile step.

Yes: preorder is root, left, right; inorder is left, root, right. Where his earlier words
quoted in this plan and in the hand-offs say "inorder" (section 4a's "The tree is inorder",
5a(c)'s "inorder traversal on a FIFO (starting with the root)"), read preorder: each
describes the operator met first. The quotations are left as he wrote them. `doc/STM.md`
now says preorder, `STMChunks.inorder` is renamed `leaf_order` (it gives the leaves, whose
order is the same under either walk), and `bin/TreeEvaluation.py` says that a compiled step
that walks the tree walks it in preorder. Today's `evaluate` does not walk: it computes by
rounds every node whose children are known.

## 6. What I could not determine by reading

- Where a word's object is evaluated today after the deposit keeps the word
  (`bin/Models.py:23122-23123`), and so how far today's look-time `interpret` already
  "follows the word→object link" on the tree.
- Whether a declared `interpret` unary can be taken today as a round's rule, and what its
  kernel writes on its node if it is (section 1.2, item 7).
- How `data/BasicModel.xml` comes to hold `interpret`: `grep` finds no `interpret.forward`
  rule in it, and the default grammar (`data/model.xml:596-621`) has only the generate
  face.
- Whether `capacity` at `bin/Models.py:23111` is the vine's bound or the pool's (section
  1.3, item 13).
- Whether rule rounds are charged to the attention meters.
- "the reading trace's action codes" for `interpret`, and any lesson that supplies
  `interpret` by name; I found neither.
- What `FragmentRead.take` needs when the fragment's node is placed by a later `push`
  rather than in the look's own round.
- Whether the look's percepts can be moved from a `LOOK` chunk to the pushed leaf's chunk
  without a second copy in the loop's state (`STMChunks.hold`'s docstring says an arrival
  "takes it as any free chunk ..., its percepts with it", `bin/Memory.py:557-559`; I did not
  follow it).
- What item 1.3's design fixes of this (`doc/plans/2026-12-04-new-proposal-for-language.md`
  says "Preorder traversal for comprehension. Visit the operator first", line 139; the
  operation-mux spec and Sigma4 were not read).
- Which rules of the code's grammars read argument before function today.
- That step 2 is equal in tree and field with the rounds supplied, and that the error of a
  wrong order is large. Both follow from reading, and neither was run.
- The turn count of 3.6 for the chart's longest sentence; I counted units by hand from the
  hand-off's table ("cat dog" is three units), not from a run.

## 7. Where the code and the hand-off differ

1. Hand-off lines 679-680: today `interpret()` puts the look's word on the vine "and
   follows the word-to-object link in one act". The stage's own comment says the deposit
   keeps the word and the object is evaluated later (`bin/Models.py:23122-23123`). Not run.
2. Hand-off lines 751-752: subject, TransVerb "is swapped first with the `swap` that
   exists". The `swap` that exists exchanges the two children of a binary node already made
   and needs such a node (`bin/Memory.py:838-842`; `NEED_BINARY_NODE`,
   `bin/Language.py:11884-11886`); it cannot exchange two entries of the vine before a rule.
   `SwapLayer`'s docstring still says "Exact 2 -> 2 rewrite of the two newest constituents"
   (`bin/Language.py:3946-3947`).
3. Hand-off lines 749-751: "a rule's node over the two entries it reads" describes today's
   operands-first application, against Alec's "the binary node (reducing operator) is placed
   on the stack first".
4. Hand-off line 749: "Words are read left to right". A look is drawn among every unread
   unit; only a supplied reading fixes the order.
5. The hand-off speaks of one `interpret`. The code has two: the look's inner choice, and a
   unary rule column of the round where the grammar declares the rule.
6. With the default `interpretBias` of 1 the look's `interpret` is no choice (`eligible`
   false), so the fork's interpret departure exists only for a bias below 1.
7. The hand-off said `done` pays no operator cost until commit `ee653410c9`, which charges
   it and corrects those lines.
