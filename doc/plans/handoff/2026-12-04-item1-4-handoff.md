# Item 1.4 hand-off (2026-12-04)

Branch `item1-4-single-stage` is the trial of the single-stage grammar. The spec is
`doc/plans/2026-12-03-item1-4-single-stage-grammar.md`; Alec's words are in its section 2 and
in `doc/plans/2026-11-23-item1-4-verbs-in-the-field.md` §9.17.5.18 and §9.17.5.19. The branch
holds `main` as of this file (merged), so one checkout is enough. The branch is merged to
`main`, or left, on Alec's word after he sees the measures of spec 3.7.

The full `make test` has run on neither `main` nor this branch since these changes. Only
targeted test files were run. One full sweep is owed on each.

Run Python as `BASICMODEL_DEVICE=cpu PYTHONPATH=bin .venv/bin/python -m pytest ...`.

## Built on the branch

| Spec step | What | Commits |
|---|---|---|
| 1 | STM is one rooted tree at position 0: `STMChunks` fields `CHILDREN`, `PLACE`, `NAMED`; `links`, `inorder`, `swap_node`, `advance`; eight entries on the vine, a rule's node takes the place of what it read | 2f21fdef62, f68ce0122f |
| 2 | One menu scored by one chooser: `score_menu`, `tree_read`, `menu_scores`, `LanguageSpace.menu`, `operator_needs`, `LanguageSpace.needs`, `TREE_OPERATORS`, `generate_logits`; `GeneratePolicy` deleted | e346a40367, 0dc0d435b7, 410f9f249f |
| 2 | Repairs after the tree and the menu | 54e484cfea |
| 2 | `bind` reads what MTM reaches (registered identities, recent LTM, the words' resolved concepts) | a82bb76b4c |
| 2 | The chooser reads the activations over symbols | 00f95fd6bf |
| 2 | A swap records the node it swapped; the reading trace replays it | 2b6cd1f939 |
| 3, D1 | Each row at its own word, by tensors (`word_column`, `write_word_column` in `bin/Spaces.py`); results equal to the commit before | 7701a04874 |
| 3, D2 part | `SentenceFork.record` and `_peer_stage_c` read no host value | aee9edcaf6 |
| tests | Look tests count the tree's 16 places | 6b19dbff1f, ea4fffad3b |

Tests of the tree and the menu: `test/test_item14_stm_tree.py`, `test/test_item14_one_menu.py`.

## Picking this up (written at the end of the session of 2026-12-04)

Start at "The unreduced tree" below: step 4, parts (ii) and (iii), are built (later the same
day; see step 4 there for what was built, what was decided along the way and what is left).
The next work is the questions step 4 raises for Alec, then the retiring of the structures one
at a time. `main` and `item1-4-single-stage` held the same commits before parts (ii) and
(iii); those two commits are on the branch only, unpushed. Alec has had each stretch pushed to
`main` and the WikiOracle pointer bumped on his word (plain `git push`; `make push` needs a
complete `make test`, which has not run).

Working notes:

- Run tests as `BASICMODEL_DEVICE=cpu PYTHONPATH=bin .venv/bin/python -m pytest -p
  no:cacheprovider -q <files>`; add `-n 5 --dist loadfile` for several files.
- The taught cut (`test/taught_cut.py`) takes about 17 minutes to teach on this machine, once
  for each test process that uses it. To iterate, save `taught_cut._TAUGHT` with `torch.save`
  after one teaching and load it in a small pytest plugin (`-p <plugin>`) that updates
  `taught_cut._TAUGHT` at import; never commit that.
- A full `make test` does not finish inside its three-hour cap here (3,293 of 8,108 cases).
  Run it in a second worktree so the working tree can be edited meanwhile.
- After any change to the STM tree or the loop, run at least: `test_item14_stm_tree`,
  `test_item14_one_menu`, `test_item14_operator_writes`, `test_item14_tree_evaluation`,
  `test_item14_tree_read`, `test_item14_one_step`, `test_item135_sentence_loop`,
  `test_item14_single_output`, `test_item14_unit_delay`, `test_item14_attend_reads_the_stack`,
  `test_item17_looks`, `test_item17_fragments`, `test_item17_reading_memory`,
  `test_loop_of_looks`, `test_stm_chunks`, `test_item12_optimization`,
  `test_chunk_journal_origins`, `test_sentence_journal`, `test_identity_threading`,
  `test_live_references`, `test_thought_operation_catalog`, `test_chooser_architecture`,
  `test_constituent_lesson`, `test_data_ownership_contract`, `test_coordinate_registry`,
  `test_item16_grid`, `test_item16_scene`, `test_whole_paths`, `test_output_walk`, and since
  step 4 (ii) and (iii) `test_item14_round_ranges`, `test_item14_loop_takes_rules` and
  `test_interpret_bias`. The single-output tests were missing from this set once, and a
  regression reached `main`.
- A case over 4 GiB is marked `large_memory` and runs only with `RUN_LARGE=1` (`make
  test_large`). `test_item16_values::test_v2_input_in_0_to_1` grew its worker by 3.4 GiB in
  the sweep; it has not been measured alone.

Failing, with what is known:

- Accepted in `test/failures_ok.txt`: `test_item18_expect::test_81` (with the taught cut it
  now reaches its omission check, where the hidden word is still observed, 0.84) and
  `test_item17_word_said_back::test_the_answer_depends_on_the_spoken_request`.
- Waiting on Alec's answer 1 below: `test_output_walk::test_answer_materialises…` (twin mint).
- By its nature: `test_whole_paths::test_omission_target_one…` (`member_cut` buffers never
  match between two runs).
- Failing on `main` before item 1.4 as well, not traced: `test_item14_meta_concept::test_b`,
  `test_item16_values::test_v2`, `test_item16_out::test_f1`, `test_item16_scene_field::test_c4`,
  `test_item16_things::test_e7_*`, `test_item17_table::test_62`,
  `test_item17_word_from_concept`, `test_item18_no_sentence_estimate` (two, `KeyError:
  'arrival_count'`), `test_item18_perceptual_scalar`, `test_item18_trust::test_51` (two),
  `test_form_subspaces::test_native_lesson_certificate`,
  `test_sentence_expectation::test_real_provisioning…`. `todo.md` marks some as waiting on
  item 1.3. `test_compiled_word_chunk::test_cuda…` needs CUDA.
- From item 1.4, not traced: `test_item18_trust::test_52`.
- Seen once, likely from step 4 (iii), not traced:
  `test_loop_of_looks::test_10_interpret_departure_keeps_the_focus_that_reached_its_word`
  failed in one run of the set with `credited departures require a positive finite proposal
  correction` (`SentenceCredit.score_function`: a departure credited at a round or look whose
  explored path recorded no proposal there), and passed 12 of 12 times run alone and in every
  other run of the set. A departure's proposal at a round is drawn since (iii) where it was
  one before; an explored path whose round has no alternative records none.
- Varies from run to run, more since step 4 (iii):
  `test_item12_optimization::test_step4_cross_brick_memory_carries_across_successive_bricks`
  (the count of situation references after a brick). Run alone it failed 1 of 12 times at
  part (ii), 6 of 16 after part (iii), and 5 of 22 with its rounds supplied
  (`take_offered_rules`, added to it with the removal of the round-by-round path). It passed
  in three runs of the set and failed in a fourth. Not traced. Seen in its runs: a path whose
  row takes `attend` at every round to the turn limit, its looks finding no word; whether
  that is older than step 4 is not known.
- The sweep did not reach the files after `test_item18_trust.py` in name order.

Decided by Alec on 2026-12-04, beyond what the sections below record: operators write in
place; the chunk journal's identities belong in MTM (STM and LTM hold M0 ideas and M1
relations only); the unary history is read from the tree; one action a round of the loop
replaces the reading trace; the parse pairs, the clause scope and the case flow go; the
occupation flow and the provenance of wholes are to be met by the chooser reading the tree
in prefix order on the grammar's seats; a look may land on a fixation no word names, and
its leaf is kept unnamed (attention without interpret); compiled sentence regions may be
lost to the one loop and ported back (`2026-12-04-item1-2-from-item1-4.md`).

## The unreduced tree (Alec, 2026-12-04)

Ruled after the hand-off was written, and it changes items 3 to 7 below. STM holds an
unreduced tree over the words: a leaf holds a value, every operator applied is a node of the
tree (its concept in `STMChunks.OPERATOR`), and meaning is a computation over the tree, made
at once and then measured. Operators write in place. The bookkeeping of a compose round that
lives outside the memories and the spaces is to be retired one structure at a time, each with
a test that its purpose is met from STM, MTM, LTM or a space: the unary history, the reading
trace (one action a round of the loop in its place, for the chooser's training alone), the
parse pairs, the clause scope, the case flow, the occupation flow and the provenance of wholes;
the chunk journal's identities go to MTM.

The order of work, and where it stands:

1. **The tree.** Done: a pool of places (`stmNodes`, 512; the vine's bound stays
   `stmCapacity`), the tree's routines scaled to it, a unary rule's node over the entry it read,
   the operator's concept on its node (`LanguageSpace.operator_concept`,
   `STMChunks.name_operator` on the journal's path), and the prefix order (`STMChunks.prefix`).
2. **The tree computed at once.** Done as a reader: `bin/TreeEvaluation.py` (`evaluate`)
   computes every node from the leaves up, equal to what each rule stores on its node today
   (`test/test_item14_tree_evaluation.py`, on trees built in place and on the lesson read by
   the model). Rules still store their values on their nodes; nothing reads `evaluate` yet.
   `bind` and `compound` keep their stored value: neither is a function of its children.
3. **The chooser reads the tree in prefix order.** Done: `bin/TreeRead.py`. Each node is a row
   on the grammar's seats (its formal arguments): what it is (a leaf's fit to each seat from its
   value, `PartsOfSpeech.value_scores`; an operator's node is its operator's `argout`), what it
   takes (an operator's `argin` seats) and flags (operator or not, arguments taken, had and
   open, which argument of its parent, where on the vine). Each operator of the menu reads the
   tree under its own attention, by how well each node is what it takes
   (`MLPTransformChooser.read_prefix`); the read enters the first hidden layer through a
   projection that starts at zero, so no score changes until it is taught. Wired into the loop's
   round (`Looks._choose_round`) and `LanguageSpace.menu`. Read with the item 1.3 design
   (`2026-12-04-new-proposal-for-language.md`): an operator with an argument open is read as
   pending; no word class is given. Not done: prefix follows the order the words were read,
   not the order of application; node values mix the two evidence lanes.
4. **The loop takes operators from the menu**, and the structures above are retired. Begun.
   The way chosen keeps every reader of a compose round working while the loop takes over
   the choice, so that each structure can then be retired with its own test:
   - (i) done: a compose choice can be given the one rule the round took
     (`only_rule` of `LanguageSpace.choose_operation` and `OperationSelectionLayer.forward`:
     the rule's kind and its place among its kind's rules; every other rule and stopping are
     off the choice; which of the rule's variants is taken stays the choice's;
     `test_item14_one_menu::test_a_round_that_took_its_rule_leaves_the_choice_that_rule_alone`).
   - (ii) done: `stage_cs_lang` (`bin/Models.py`) takes `word_rounds` and `closing_rounds`,
     each `(first, count)`, in its four round loops; `first` may be `[B]`, each row at its own
     round (a row the gate leaves out then stands at slot -1 and writes nothing). `(0, 0)` runs
     no round: an arrival then deposits its word and no more. `only_rule` goes to each round's
     choice. `deposit=False` is a round with no word, on the closing's NULL payload, its gate
     the rows that take the round. Not given, every round runs as before
     (`test/test_item14_round_ranges.py`: an arrival or a close made whole and made in pieces
     leave the same state, by round number and with each row at its own round).
   - (iii) done: the loop takes the compose rules.
     - The round's choice (`OperationSelectionLayer.choose_look`, `rules`) scores the compose
       rules' columns of the one menu beside `attend`, `done` and the fragments: rule `j` is
       action `2 + K + j` for `K` fragments, the binary rules and then the unary ones. The
       round history (`Attention.RoundHistory`) records `fragment` and `rule`; a row that
       took a rule makes no look and stays open (`ComposeRounds.choose`).
     - The loop (`Looks._run_compose_loop`) carries each row's next slot (its current word, how
       many of that word's three rounds are taken, how many of the closing's). Where a row
       took a rule the body calls `packed_round` (`bin/Models.py`, beside `packed_arrival`; the
       fifth entry of `Looks.compose_state`), which runs one round of (ii) for that rule
       alone at the row's next slot: the current word's while a word is left, else the
       closing's. An arrival runs no round (`word_step(loop=True)`), and the sentence's close
       runs no closing round; it still writes the sentence's root.
     - What is offered (`Looks._offered_rules`): a rule is offered where `LanguageSpace.needs`
       holds, the row has a slot free, and the grammar's own compose choice could take it at
       that slot (`packed_legal`, the seventh entry of `compose_state`:
       `choose_operation(legality=True)` returns the rules with a variant open and whether the
       choice could stop; nothing is chosen or written). A rule taken therefore applies, and
       always uses its slot, so a replayed path stands at the same slots.
     - A row's look state stands over a round in which it made no look (`stands` in the
       loop's body): its field, trace and place.
     - The fork (`bin/SentenceFork.py`) is unchanged. A departure at a slot means what it
       meant: the round at that slot takes another action than the one recorded. With
       `only_rule` the alternatives left to it are the rule's other variants; which rule is
       taken is now the loop round's own departure (`close_round` of the draw, replayed and
       masked by `Looks._round_options`).
     - `test/test_item14_loop_takes_rules.py`: the choice with the rules on it, a row that
       took a rule stays open, and on a sentence read through the loop every compose choice
       is one round for the one rule a round took, at the row's next slot, and is applied.
   - Decided along the way, each to be confirmed by Alec:
     1. **The offer is narrower than spec 3.2.** The spec holds a rule back by its need alone.
        The compose choice also holds rules back by references, cases, the relative field and
        the closing's deadline, and a rule offered by need alone was often one the choice could
        not apply: the round then applied nothing. The offer is `needs` and what the choice
        could take. This costs a second pass of the compose choice at each round; it goes when
        those structures are retired.
        **Ruled by Alec, 2026-12-04:** "Restricting the grammar to only possible choices is
        fine." It stands.
     2. **`done` at the close.** With no word left, `done` can be taken where the grammar's
        closing could stop (the tree fits its close), whether or not `done` runs
        (`choose_look`, `done_open`). Before, `done` was the one operator that could be taken
        there and the closing's rounds could stop; without this a model with the default
        `* -done` must take a rule at every closing slot while any can be taken. Where the
        tree does not yet fit, `done` cannot be taken and a rule must be, as the closing's
        rounds forced before.
        **Ruled by Alec, 2026-12-04:** "When the thinking process is through, it should call
        done(). Forcing that should happen at the last action of a sentence, since otherwise it
        would be cheaper not to call it (with the operation penalty)." As built: a row's rounds
        end by `done` and by nothing else. At a row's last action (no word left and no rule
        that can be taken or no closing slot free, or no turn left) `done` alone can be taken,
        whether or not it runs; before that, with no word left, it is one choice beside the
        rules where the close could stop. `ComposeRounds.choose` records `done` for any row it
        closes, whatever a replay named for it, and takes no rule in a row with no turn left
        (`test_item14_loop_takes_rules`: `test_done_is_the_one_end…`,
        `test_a_sentence_ends_by_done…`, `test_a_row_out_of_turns…`). What the ruling does
        not yet meet:
        - `done` is charged (built 2026-12-05): `Looks.operators` counts the `done` that ended
          each row of the sentence, chosen or forced, `WholePaths.operator_count` adds it, and
          `not_trying` charges MAX_N where the count less that `done` is zero. Every path pays
          the same `operatorCost` for it, so calling it early is not dearer than being forced
          to it. `Language.operator_ceiling` counts one more operator for it.
        - Under `* -done`, `done` is taken (the action is recorded and the row closes) though
          its flag is down. The flag only keeps it off a choice against another operator
          (but for the close's, beside the rules, where the close could stop); there is
          nothing else of `done` to run. A forced `done` is no choice (`eligible` false), so
          it draws no departure and no credit.
        - Before this, on the loop's path, a row already closed only by `done` (chosen, or
          taken where nothing else could be), but for two cases now closed: a replay that
          named a look with no word left, or a rule in a row out of turns. The path with no
          packed grammar (`Looks._advance_round`) could still end without `done`; it is
          removed since (item 1 of "Left, in order"), so every row of a reading walk ends by
          `done`.
     3. **Slots at the close.** With no word left a rule is recorded in the closing's slots,
        the last word's three or not; a rule taken while a word is left is recorded in the
        current word's.
        **Ruled by Alec, 2026-12-04:** the limit of three rounds a word is to go ("I think
        remove it asap"), and the closing's budget with it: what bounds a row's rules is the
        turn limit and the operation penalty. The slot numbering goes too (the trace is one
        action a round of the loop; the fork addresses a round), so this choice ends with it.
        Not built; see "Removing the three rounds a word" below.
   - Left of step 4:
     - An untaught chooser takes what its scores say. At the close of the lesson's "cat dog"
       one model took the same unary rule at every closing slot (each applied). Nothing in the
       scores holds a rule back yet; the path's cost does (`operatorCost`), by credit. Bears on
       question 5 below.
     - After a compose fork's departure the rounds that follow replay the looks and rules of
       the path departed from (`Looks._round_options` replays every round where the departure
       is neither a look's nor a round's). A replayed rule that the new tree cannot take
       applies nothing and still uses its slot. Before, the compose choices after a departure
       were free.
     - A round that takes a rule still runs the look's machinery for no row (no host read
       skips it), so a round costs a look's work, and the look history holds a turn for it
       (no word, not interpreted).
     - The feedback a word's rounds give the next word's symbols is now that of the word's
       last round that gave any (`word_step`, `taken`), not one plan over its three rounds.
     - The round-by-round path of looks (`Looks._advance_round`) is gone since; a sentence
       with no reading walk and the pipeline outside sentence transactions still run a
       word's three rounds and the closing's inside the arrival (item 1 below).
     - Time: the set of "Picking this up" ran in 18 minutes after (ii), 27 after (iii) and 19
       after the ruling on `done` (six workers, five for the first; the taught cut loaded
       from a file), so the 27 was not the code alone and no slowing is shown. The second
       pass of the compose choice at each round is still a cost. Not measured: one sentence
       alone, and the compiled loop (`torch.while_loop`) beyond the set's own compiled cases.
     - The set after (iii): 457 passed, 2 failed, both on the list above
       (`test_output_walk::test_answer_materialises…`, `test_whole_paths::test_omission_target_one…`);
       after (ii) alone, 448 passed and the same 2; after the ruling on `done`, 460 passed and
       the same 2. No full `make test` was run.
   - The risk named before these parts, for the record: the fork of explored paths
     (`SentenceFork`) replays and departs by slot (`round_visits`, `resume`, `record`,
     `mask`), and `open_compose_loop` carries its state through the loop with a budget of
     closing rounds.
   - Tests changed with (iii), and why. The loop's entries grew (`compose_state` has seven):
     `test_interpret_bias`, `test_loop_of_looks`, `test_item14_attend_reads_the_stack` unpack
     the rest. A round may take a rule, which makes no look: `test_item14_one_step` (a, c) now
     state that (c no longer says no round is a choice); `test_loop_of_looks::test_1_2_3`,
     `test_item14_unit_delay` (a) and `test_item14_attend_reads_the_stack` (a) count looks by
     the rounds that looked and supply every round as a look
     (`reading_fixtures.take_no_rule`); the close still takes a rule there where the stack
     does not fit. `test_sentence_journal::test_word_and_closing…` supplies the rounds
     (`reading_fixtures.take_offered_rules`: one rule after each look and one at the close).
     `test_item14_round_ranges` makes the whole call itself beside the pieces, since the path
     no longer makes one. `FragmentRead.complete` reads the fragments' columns alone.
   What a compose round writes today is in item 4 below.

   **Removing the three rounds a word (ruled 2026-12-04; read, measured, not built).** The
   layout of three columns a word and a closing block of `2 * stmCapacity` for each sentence
   is written and read in these places; each must move before a rule can be taken outside it:
   - Written: `stage_cs_lang` (`slot = 3 * index + round`, the closing's
     `3 * width + group * closing_width + round`, and the local window `journal_columns` of
     three and the closing's budget); `_sentence_journal_layout` (a frame for each column);
     the loop's slot counters and `packed_round` / `packed_legal`.
   - Read by position: `ReadingIndex.recorded_program` (each read word's three columns in
     turn, then the closing's: the order of the program), `SentenceField.move_support`,
     `GrammarLessons.sentence` (and its caller, `bin/Models.py` about 20850),
     `_compose_round_owners` (which sentence owns a column), `SentenceFork`
     (`slot >= 3 * width` tells the closing; the reservoir keeps `word` and `slot`),
     `compose_slots` / `_compose_forced_slots` and `SentenceCredit`'s `compose_round`,
     `Language.operator_ceiling` (`3 * words + 2 * slots` in MAX_O), `bin/eval_nanochat_grammar.py`.
   - Already free of position: `STMParse.program` orders arrivals and applications by their
     stamps (`word_events`, `parse_order`), not by column.
   - The path with no packed grammar cannot go in the same change and must go first. It
     wrote the same slabs by word, three rounds inside each arrival, for: a model without
     native support (`Looks._advance_round`; removed since, item 1 of "Left, in order"), a
     sentence with no reading walk (`for word in range(W): arrival(word, rows)`), the
     pipeline outside sentence transactions (`run_cs_lanes_banked`), and the whole call
     `test_item14_round_ranges` makes. While the last three stand, two layouts of one slab
     would be a switch between the old grammar and the new.
   - Steps proposed, each to leave the set passing: (1) item 1, the path with no packed
     grammar removed; (2) `recorded_program`, `move_support` and the lessons order by the
     stamps as `STMParse.program` does, checked equal to today's programs; (3) the loop hands
     the stage its column, the sentence's base and the round, a sentence's block as wide as
     the turn limit and one more, the journal's window one column; (4) the fork's reservoir
     keeps the round, and `compose_round` of the draw names a round; (5) the slot counters,
     `word_rounds` / `closing_rounds`, the closing budget and their term of MAX_O go.
   - `rounds_left`, **ruled by Alec, 2026-12-04:** with no budget of rounds the compose choice
     reads the turns left in the sentence ("Turns left sounds useful in its decision"). To
     apply at step (3), when the columns move: the code the chooser reads (`budget_code`)
     takes the row's turns left (`walk.limit` less the round), in the round and in the
     reading of what a round could take. Not yet settled by the ruling: the closing's
     deadline and its `stranded` case compare the same number with what the tree must still
     reduce; with turns left they would force a reduction only at the row's last turns.
   - The ruling on `done` supposes it is charged ("otherwise it would be cheaper not to call
     it (with the operation penalty)"): built 2026-12-05, see the note under the ruling.
     Decided without a ruling: the forced `done` of a row out of turns is charged like a
     chosen one, and it stands at the round after the row's last turn, so a row can take
     `attentionBudget` looks or rules and then `done` (the limit is not lowered by one to
     make room for it).
   - Measured with the limit in place (2026-12-04, the small canonical model of
     `test_item18_expect.lesson`, the taught cut, greedy path, turn limit 32):

     | Untaught, default grammar (`* -done`), four models | rules taken | rounds |
     |---|---|---|
     | "cat" (1 unit) | 16, 0, 16, 16 | 18, 2, 18, 18 |
     | "cat dog" (3 units) | 17, 16, 16, 19 | 21, 20, 20, 23 |
     | "the cat ran" (5 units) | 17, 16, 16, 22 | 23, 22, 22, 28 |
     | "the big cat ran" (7 units) | 18, 16, 16, 25 | 26, 24, 24, 33 |

     An untaught row takes about as many rules as the limits allow: the closing's 16 in
     nearly every case, and in one model three after each word as well, which reached the
     turn limit on the longest sentence (33 rounds, the last the forced `done`; every unit
     was read). So today the closing budget and the three a word are what bound an untaught
     row, not its scores. Without them a row can spend its turns on rules after its first
     word and leave words unread; that is the number behind "introducing the grammar more
     slowly".
     Taught: the determiner and noun lesson of `test_item17_fragments.taught_lower` (`lower`
     its one rule, six passes of four sentences): `lower` composed in 4 of 4 sentences at
     every pass, one rule and five rounds a sentence, no row at the turn limit. With one
     rule available this lesson cannot take more, so it says little of the limit. Not run:
     the same counts after the removal (not built), and a lesson with the whole grammar
     running (none in the set teaches one in reasonable time that I know of; the canonical
     lesson named under "Left, in order" was not located).

## Left, in order

1. **The Python `step()` path removed (D5 part iv).** Done before this file's later parts:
   commit 93748fe129 removed `Looks.step`, and the failure this item named
   (`test_item14_attend_reads_the_stack::test_a`) passes; the patch saved beside this file no
   longer applies and is not needed. Done after it (2026-12-04): the round-by-round path of
   looks is gone too. `Looks._advance_round` and `Looks._arrive` are removed and every model
   with a reading walk is given the packed grammar (`compose_state`), with native support or
   without; nine tests of the set had reached the old path (in `test_data_ownership_contract`,
   `test_item12_optimization`, `test_item17_looks`, `test_whole_paths`) and pass through the
   loop (`test_item14_loop_takes_rules::test_a_model_without_native_support…`). What still
   writes a word's three rounds inside its arrival, and so still stands before the three
   rounds a word can go:
   - **A sentence with no reading walk: cannot follow the loop; for Alec.** It is one
     configuration, `attentionBudget` 0 ("the ordinary-composition control: no bracket walk
     or thought read is performed", `ModelAttention.stage_input`), and one test reaches it:
     `test_math_chain::test_zero_budget_loads_and_trains_the_ordinary_vp_without_attention`,
     which requires that every word arrives and is composed while no attention is spent
     (`_attention_words` None, every meter's `spent` 0). The loop's turns are the attention
     budget and a word arrives by a look, so at budget 0 the loop has no round and no word
     arrives. Its words still arrive in order, each with three rounds inside its arrival, and
     its close runs the closing's (`for word in range(W): arrival(word, rows)` in
     `_run_sentence_word_bricks`). To decide: what budget 0 means under the one loop (a loop
     whose words arrive in order with no look, on a turn limit of its own; or the control
     goes). Not changed.
   - The pipeline outside sentence transactions (`run_cs_lanes_banked`: a forward with no
     sentence, as the tensor body alone or the standalone compiled kernel): done, 2026-12-04.
     Outside a sentence there is no loop, and a rule is taken only by a round of the loop, so
     the stage it is handed runs no round (`word_rounds` and `closing_rounds` `(0, 0)`). The
     two tests found to reach it (`test_output_walk::test_reverseoutput_evaluation…`,
     `test_medium_term_memory::test_complete_forward_body_does_not_access_the_pool`) tried and
     applied no rule there before the change either: no word is admitted without a sentence
     (1.8 §68.89). Whether some configuration admitted words there and composed is not known;
     if one did, it no longer composes. Decided by me, to be confirmed
     (`test_item14_loop_takes_rules::test_outside_a_sentence…`).
     **Not the end state (Alec, 2026-12-05).** He does not accept "no sentence, so no loop".
     His words: "So animus in particular? I've watched animus, he looks all around even if he
     isn't thinking, so he must have an attention loop also (even if he doesn't use
     language)." (Animus: `doc/Personalities.md`, order zero only, no symbols; not in `bin`
     or `data`.) With his earlier ruling that a grammar may allow attention and output
     without the operators that work on words, the direction is: the one loop runs for an
     input whether or not it is a sentence of words, and with no word operators its menu is
     attend, output and done. Not built. More of his words (2026-12-05): "it has an
     opportunity to think and act, even if that is nonverbal. But 'words arriving' doesn't
     happen; attention is directed via some conceptual activation, and the attention dictates
     what animus sees (please remember animus is just a name for animal cognition, it's ok if
     we don't have that model fully written yet). ... We would still be able to behaviorally
     condition them, for example, of put them in front of a mirror and see what they do."
     The reading of the session relaying it, not his: a round of the loop is conceptual
     activation directing a look, and the look decides what is seen; a word is only what a
     look finds where the attended place holds text, so nothing arrives except by a look, in
     any configuration. Animus need not be built now. **Approved to build (Alec, 2026-12-05:
     "Sounds great, please code it up.")**, as that session put it to him, in this order:
     (1) the `attentionBudget` 0 control with its looks supplied in reading order, then the
     three rounds inside an arrival and the per-word slots removed, `rounds_left` becoming
     the turns left; (2) the one loop runs for an input that is not a sentence of words, the
     same round and the same `_run_compose_loop`, its menu attend, output and done where no
     word operator is offered, held back by the flags and the needs, with no second loop and
     no switch on configuration; this replaces "the stage runs no round" as the end state;
     (3) a look can land on what is not text: one bank of every occurrence, a window that is
     a region of the three axes, a look's place encoded through the occurrence's own range,
     so that what a row sees of an image is what its looks took in. (2) and (3) each get a
     plan here before code. Not asked, and waiting: an Animus configuration, the mirror
     (outputs changing what is next seen), conditioning beyond what the lessons do. Grammar
     changes that belong to item 1.3 are another's work. What reaches this path today, what the loop would
     need there, and what the change above removed are under "The loop outside a sentence"
     below.
   - The whole call `test_item14_round_ranges` makes beside the pieces: a test's own call,
     which goes when the whole call does.
   The set with the 28 files after this step: 731 passed, 13 failed: the two known ones,
   the two that vary (`test_item12_optimization::test_step4…`, `test_loop_of_looks::test_10…`,
   see "Failing, with what is known") and the nine listed below as failing before step 4.
   Left unused by the removal and not yet deleted: the branches of `Looks._read_round` and
   `Looks._step_round` for a round not scheduled by the loop (`scheduled is None`), and
   `arrival()`'s branch by a word's number where a reading walk exists.
   **A regression of step 4 (iii) found outside the set and repaired here.** Where the compose
   choice is a compiled brick (a model not in training, the compile backend on), the round for
   one rule and the reading of what a round could take are graphs of their own, and the
   compile guard refused the recompilation (`Unexpected model recompilation in
   choose_operation`). `CompileGuard.compose_choice_phase` now names them. Seen in
   `test_tied_operator_reconstruction::test_snapshot_preserves_backward…` and
   `test_runtime_split_ingestion::…::test_store_truths_records_truths`, which pass again. The
   set of "Picking this up" does not reach a compiled compose choice; the 28 files run for
   this step (those naming the tensor pipeline or a zero budget) are worth adding to it.
   Of those files, failing at the commit before step 4 as well (c5d2f930f9), not traced:
   `test_query_phase_permissions::test_checked_executor_is_masked…[generate]`,
   `test_peer_pipeline` (two: `test_functional_stm_push_matches…`,
   `test_functional_stm_state_is_fullgraph…`), `test_item4_review::test_native_s_gain…` (two),
   `test_compiled_word_chunk::test_cuda…` (needs CUDA),
   `test_word_store::test_missing_surface_snapshot…`,
   `test_math_chain_section14::test_forced_c_e_closings…`,
   `test_sweep_repairs::test_noncanonical_forward_preserves_staged_symbol_slab_views`.
2. **The operator write test** (Alec, 2026-12-04; begun 2026-12-04: the table
   `Language.STORES` / `LanguageSpace.writes` and `test/test_item14_operator_writes.py` run every
   compose rule's kernel and its application to a tree; the thought operators, `attend`, `next`,
   `done` and the generate rules are checked against their declaration and are run one by one
   when the loop applies them, items 4 to 7): a new
   `test/test_item14_operator_writes.py` runs each operator on a small state, snapshots the
   STM tree, the conceptual activation and every other store (concept store, LTM, discourse,
   percept store), and asserts that only the declared ones changed. The declared set per
   operator is one table in the code beside `operator_needs` (`bin/Language.py`, about line
   6535), read by the test.
3. **Operators take no operands** (same ruling; Alec, 2026-12-04: "I like the operators writing in
   place"). Begun: an operator of the grammar called with no operands (`GrammarLayer.__call__`,
   `in_place`) reads the end of the vine of the stores it is bound to (`bin/OperatorStores.py`,
   `LanguageSpace.operator_stores`) and writes its node there; a round opens the stores on the
   row's tree and takes the tree back, so the loop's capture sees no tensor mutated. Checked
   equal to the kernel on handed operands and its choice applied, for every compose rule but
   `bind` and `compound` (their referent and cases come from the round that chose them). No
   production caller uses it yet: the compose rounds still hand operands. It is called by the
   loop in item 4; the operand face of each family goes once its callers are moved. Before:
   the operators in
   `bin/Language.py` (`forward(self, left, right)`, `reverse(self, parent, ...)`) read the
   end of the vine and the conceptual activation where they are and write there. One
   operator family a commit (unary, binary compose, the generate side, the thought
   operators), each checked equal to the commit before. The grammar's argument concepts
   (`PartsOfSpeech.formal_arguments`) are not part of this.
4. **Compose rules applied by the loop (D5 parts i to iii).** Read 2026-12-04, not built. What
   a compose round does today is more than the rule: after the choice
   (`choose_operation`) it writes the clause scope, the chunk journal
   (`ChunkJournal.apply`), the case flow, the occupation flow, the provenance of wholes, the
   parse pairs (`STMParse.apply`) and the trace slabs reconstruction and credit read
   (`operation_values`, `action_slab`, `position_slab`, the log-probability slab), about thirty
   carried tensors, in `stage_cs_lang` (`bin/Models.py`, the rounds from about line 23700).
   The compiled path already has one round as a function, `_apply_round_step(round_idx, slot,
   j_col_idx, carry, closing_flag=..., ...)` (about line 23514); the eager path beside it
   repeats the same steps inline. The way in that keeps every reader:
   - the round's choice (`OperationSelectionLayer.choose_look`, `bin/Language.py`) scores the
     look operators only (`_look_menu_columns`); give it the compose rules' columns of the same
     menu, held back by `LanguageSpace.needs`;
   - where a row takes a compose rule, the loop's body (`Looks._run_compose_loop`) runs one
     round of the existing machinery with that rule forced (`replay_action`), through a new
     entry of `Looks.compose_state` beside `arrive`; the rule's node is written by the
     operator's operand-free call (item 3), the bookkeeping by the round as today;
   - an arrival deposits its word and takes no round (the three rounds after a word go), and
     the closing rounds go; `done` ends the row;
   - the trace keeps its layout while its readers are moved: a rule taken after word `w`
     arrives is recorded in `w`'s next free slot of its three, a rule taken after the last
     word in the closing slots. A row with no free slot is offered no compose rule: a limit
     beyond the needs of spec 3.2, to go when reconstruction and credit read one action a
     round.
   Results will differ from the commit before by design (the model chooses when to compose);
   it is accepted on lessons 1 to 3 of spec 3.6. Before: the loop's rounds are the
   budget (`attentionBudget`) with `done` ending a row by mask; the closing rounds join the
   same rounds; STOP goes.
5. **Generate's choices as rounds of the loop (D3):** `_reconstruction_while_loop` in
   `_output_generate_walk` (`bin/Models.py`, about line 14105; called from
   `WholePaths.output`, `bin/WholePaths.py:133`) goes.
6. **The thought episode on tensors (D2).** A rewrite, in four steps, each checked equal:
   - the work meter: `QueryWorkBudget.consume`/`require` (`bin/QueryWork.py:46-64`, 56 call
     sites) become a `[B]` spent tensor with masked callers;
   - the episode store: `_what_slots[b]` deques, `_episode_live[b]`, `ThoughtRecord`
     (`bin/Thoughts.py:708-752`) become preallocated slabs: action and operand slots
     `[B, budget]`, depth and parent, the meaning `[B, 3, D]` with a role mask `[B, 3]`,
     evidence `[B, 2]`;
   - the 13 executors of `bin/Queries.py` (from about line 1780, `THOUGHT_EXECUTORS` at
     1838; 62 host reads), one family at a time;
   - `_run_selected_thought_once` (`bin/Models.py:6060-6625`) and `ThoughtClosing.close`
     (`bin/ThoughtClosing.py:146`) by row mask.
7. **Thought operators applied by the loop (D4);** the end-of-sentence episode goes.
8. **Tests and docs (E):** the stage tests move to the one loop; the docs describe the loop.
9. **Spec step 4:** the five lessons of 3.6, and the measures of 3.7 against `main`, written
   to `doc/benchmarks/`.

The equality check used for D1 and D2: run the canonical lesson (explore 0 and 1) and the
ladder (eager and compiled) on the commit before and after, save every tensor, and compare.
`wholeSpace.member_cut` buffers never match between two runs (entropy-seeded generator,
`bin/MemberCut.py:164-169`).

## The loop outside a sentence (found 2026-12-05, nothing built)

Asked by Alec through the relaying session after `5d123aa31d`: who reaches the path where
`_sentence_ends` is false, what the loop would need there, and what that commit removed.
Found by a local recorder (a `-p` plugin, not in the repository) over the whole `test`
directory at `5d123aa31d`.

**When `_sentence_ends` is false.** It is true only inside `_sentence_run`, with a grammar
that has an operator beyond the field's (`intersection`, `union`, `not`) and the
substrate's (`pi`, `sigma`), and with an operation layer on the language space. `forward`
opens the run itself when the grammar has such operators. So it is false (a) for a grammar
with no such operator, and (b) when a test or the compiler calls an inner body
(`_forward_body`) directly.

**(1) Who reaches it: 47 tests in 25 files, none with an image.**

- (a) No word operators, 44 tests. These never enter the per-word forward at all, so they
  never reach the grammar's stage and `5d123aa31d` did not touch them.
  - Numeric input, mixing binding, 15 tests: `test_basicmodel.py` (12: the simple model,
    its type variants, the subspace activation pipeline) and `test_compiled_word_chunk.py`
    (3, the aligned chunk loop). Grammar: field and substrate operators, or none.
  - Text with a field-only grammar or none, 29 tests: the reading tests on a model with no
    grammar (`test_item17_reading_memory`, `test_item17_echo`, `test_item17_request_read`
    grammar-free, `test_item17_one_reconstruction`, `test_item135_look_history`; these do
    take looks, inside a run, with nothing to compose), and field or definition tests
    (`test_concept_output`, `test_field_binding`, `test_primitive_properties`,
    `test_concept_memberships`, `test_definition_integrity`, `test_order0_attended_field`,
    `test_objective_ownership`, `test_stem_word_intervals`, `test_word_admission`
    `MM_text.xml`, `test_item20_round6_loop`, `test_reconstruction_roundtrip`,
    `test_fineweb_preflight`, `test_analyse_chunking_forward`, `test_sweep_export_repair`,
    `test_sweep_parallel_boundary`, two of `test_basicmodel.py`).
- (b) A full word grammar whose inner body is called outside a run, 3 tests, all text,
  aligned, budget 32, two words: `test_output_walk::test_reverseoutput_evaluation_uses_its_policy_with_input_trace_present`,
  `test_medium_term_memory::test_complete_forward_body_does_not_access_the_pool` (eager and
  traced by the compiler), and `test_item14_loop_takes_rules::test_outside_a_sentence_no_compose_rule_is_taken`.
  Only these reach the pipeline `5d123aa31d` changed.
- Two more reach the older composition outside a run without that pipeline:
  `test_compile_static_loop::test_per_word_accumulator_is_fixed_length_not_word_count` and
  `test_bounded_stm_fold::test_sentence_end_reduces_toward_root`.
- No configuration with an image reached it: no test forwards an image through a model
  whose grammar has no word operator. Whether a shipped configuration does was not checked
  beyond what the tests build.

**(3) What `5d123aa31d` removed: rounds that applied no rule, in the tests that reach
them.** With the old rounds put back by a local plugin, the three tests of (b) pass and:
in `test_output_walk` the compose choice was called 76 times and no row was active in any
call; in the other two no compose choice was made. Across the whole suite the recorder saw
5 compose choices outside a run and none applied. This is evidence from three tests of
two words, not a proof for every caller.

**Two things my account of that commit got wrong.**

- Composition outside the loop is not gone. `_stm_word_rounds` (three rounds a word, slot
  `3*word+index`, called from `_per_word_body_step` and `_peer_stage_b`) and
  `_stm_reduce_to_single_S` (the closing sweep, `2*capacity` rounds capped by
  `syntacticOrder`, slot `3*count+closing_index`) still run outside a run, through
  `_stm_operation_step`. They are also readers of the three-rounds-a-word slot layout that
  the reader map missed, so they are in scope when that layout goes.
- The docstring of `test_outside_a_sentence_no_compose_rule_is_taken` says a compose rule
  is taken only by a round of the loop. The test checks only the stage's trace and the
  rounds handed to it; the sweep above can still take one. The docstring is to be
  corrected when the sweep goes.

**(2) What the one loop needs that these forwards lack.** Today the loop exists only inside
`_run_sentence_word_bricks`, and each of these is built from a sentence of text:

- A walk to look with. `ModelAttention.stage_input` opens it (`_attention_open`) as a
  `SentenceReading` over text units: their texts, byte spans, forms and native poles. A
  numeric stem never enters word staging and an image is read once at the opening. This is
  the 2026-12-03 note: attention as built is over text, not space.
- A chooser. It is the language layer's operation layer; a model without one has nothing
  that chooses among attend, output and done.
- The sentence transaction the loop writes through: the fork, the journal, the fields, the
  reconstruction.
- The request read (`RequestRead`, sized by `requestReadWidth`) and the attention meters.
- A turn limit. It is derived from the attention budget and the count of text units.

So step 2 (the loop for an input that is not a sentence of words) needs, at the least, a
walk whose units are not text, a chooser where there is no operation layer, and a decision
on what the transaction is for such an input. Its plan is not written yet.

## `attentionBudget` 0 with supplied looks: tried, not built (2026-12-05)

The relaying session's choice (not Alec's ruling): make the budget-0 control one whose looks
are supplied in reading order on a turn limit of its own, so the three rounds inside an
arrival can go; keep `test_math_chain::test_zero_budget_loads_and_trains_the_ordinary_vp_without_attention`;
stop and report if "no attention is spent" there means something a supplied look breaks.
It does. In a scratch copy (discarded; nothing committed) the loop ran at budget 0 with
looks supplied in reading order, and the test's own assertions then fail three ways:

1. **A reading is published.** The path's understanding and its cost read the path's
   reading, so `model._attention_words` is no longer `None`, which the test asserts after
   every batch.
2. **The looks are charged.** A published reading's looks are counted against the attention
   meters, whose allowance at budget 0 is zero (`QueryWorkExhausted`). The test asserts
   every meter's `spent` is 0. Not charging them at budget 0 would be a switch on
   configuration.
3. **A learned module is added.** The loop needs the request read, which is not installed
   at budget 0 today, so the control would gain parameters it does not have.

Also undecided: what its turn limit is (the trial hand-set 64; it needs a derivation or a
default in `data/model.xml`), and whether rules between supplied looks are chosen by the
chooser. The configuration and the test are unchanged. Until this is ruled on, the three
rounds inside an arrival and the per-word slots stay, because budget 0 still arrives
through them; steps 2 and 3 of the approved order wait behind it.

**Alec's ruling (2026-12-05), which answers it.** His words: "The mental operations are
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

The relaying session's reading, which is theirs and not his:

- One flat menu, held back only by the needs and the offer; one budget, and every operation
  taken is charged to it: attend, interpret, the compose rules, output, and `done`.
- The round of open attention always happens and is what lets output be taken with no
  attend. Read as not charged, since it is not chosen. This is the reading most in need of
  his word.
- So a configuration in which words arrive and are composed with nothing spent cannot
  exist. `attentionBudget` 0 means no chosen operation: the open attention round, then the
  sentence ends.
- `push()` for an animal mind, `interpret()` allowed to Animus, and replay by `query()`
  with `intuit()` are design notes for later. Nothing of them is built.

**Further rulings (Alec, 2026-12-05), relayed.**

- The line between Animus and Basic is the reducing operators, not `push()`. His words:
  "Lets make that the case. The real line is symbols, not recursion, and those are necessary
  for language." So an Animus grammar may be offered attend, output, done and a `push()` or
  `interpret()` that builds a vine, and is not offered the operators that reduce the tree.
  Design; not built.
- "Chunking should be able to be enhanced via STM rehersal, even though it can also be
  explicitly taught". Design note; not built.
- The goal of this branch: "let me know how the whole-loop implementation goes. Once that
  works to pass tests, we should merge this branch so that 1.3 and 1.2 can have that major
  architectural piece." The relaying session takes "passes tests" to mean the whole suite
  shows no failure that the baseline at `main` (`c2da3aab78`) does not also show, and does
  the merge itself. Nothing is pushed from here.

**`push()` and `interpret()` (Alec, 2026-12-05), relayed. After the three rounds and the
slots are gone; its plan is written here before any code, and the work stops at the plan.**
His words: "lets leave push and interpret as separate. push() will push a word on the stack,
and interpret() is a unary that sits above it and selects object-concept replacement. So
animus and basic both get push(), basic gets interpret(), and the complexity of the grammar
increases quite a bit because now interpret() must be added to the stack before push() for
words. Lets provide both and see what solution basic adopts in the field." Earlier the same
day: "push() and interpret() vary primarily in that interpret follows the word→object link.
So both can have push. So I wonder if interpret is really necessary, since the activation
tie between word and object renders them isomorphic, and probably gives them the same
connection weights eventually."

The relaying session's reading, which is theirs and not his:

- `push()` puts what the look found on the vine as a leaf and follows no link. Today
  `interpret()` does that and follows the word-to-object link in one act; the act is split.
- `interpret()` becomes a unary on the menu, a node over the pushed leaf, whose value is the
  leaf's object concept in place of the word's where the word has one. Offered to Basic,
  not to an Animus grammar; `push()` to both. Both are charged to the budget.
- "added to the stack before push()" is read as the prefix order of item 1.3's design. Not
  to be settled here: `interpret()` is to be built as a unary over an existing leaf, and the
  prefix-first order is item 1.3's.
- No rule forces `interpret()` after a `push()`. The measure to report once built: how
  often a taught Basic takes `interpret()` over a pushed word, and whether
  `TreeEvaluation.evaluate` differs with and without it on words that have a stated tie.
- The plan must list what reads the look's `interpret` today (the look's
  interpret-and-spread, the fork's interpret departure, the reading trace's action codes,
  the lessons that supply `interpret`), which tests change, and what is not ruled on.

**`push()` and `interpret()`: Alec's later answers (2026-12-05, relayed), which replace the
reading above where they differ.** The plan is still to be written from these, as a
document only; code for it waits for his review of the plan. In particular the reading
above that `interpret()` is built as a unary over an existing leaf, with operator-first
left to item 1.3, is withdrawn.

On four points put to him (order on the stack, when `interpret()` is offered, a word tied
to several objects, the lessons), his words:

"1. The tree is inorder. so we are placing interpret() on the stack as an operator, and
then we are calling push() to place its result on the stack.
2. Interpret need to be on the tree. This highlights an interesting point: we are not doing
any reductions until a compilation stage, we are just building a WFF. That context will
probably be useful to the parser/chooser.
3. choosing by activation probably makes sense, but the order at that place (as determined
by the chooser, that has access to the part-of-speech and possibly the order of each word)
should probably figure in (we can do a simple implementation first and provide more context
if necessary: hopefully the order will be able to be read from the tree).
4. Ah. No, the interpretation should not happen immediately, otherwise we lose the
linguistic context that the chooser will need for WFF assembly."

On whether the binary rules are placed operator first too: "I am talking about an in-order
tree traversal, which means the binary node (reducing operator) is placed on the stack
first. So for SVO, NP1 VP NP2 will be:
VP NP2 NP1
applied to the tree as it is executed stage by stage, and we will have:
VP1 NP2 NP1
VP2 NP1
S
I subscribe to the (true) school of thought that S is just VP."

On reading order against stack order: "* subject verb object — probably goes on the vine.
* verb object — gets reduced after reading. * subject TransVerb — is left on the stack, and
is swapped (where TransVerb denotes just the head of a subtree, since we are not reducing
the WFF until understanding stage)."

On three further questions. Is a join a separate rule node, or the verb's own node taking
the object as its child: "S is a derivation that combines NP and VP. the head of that
little tree is that S (it doesnt have content of its own, it denotes the state of cognition
after the function application)." What tells the chooser that subject, TransVerb needs a
swap: "if it gets applied to the tree in the wrong order, it makes trash and will get a big
error." What differs from today's join and `swap`: "There is no join, there are just the
derivation rules."

The relaying session's reading, which is theirs and not his:

- The loop builds a well-formed formula and reduces nothing; values are computed when the
  tree is computed (`TreeEvaluation.evaluate` at `done` is the nearest thing built).
- `interpret()` is taken before the `push()` it stands over: a node with its argument's
  seat open, which the `push()` fills with the word. Nothing is replaced then; the leaf
  stays the word and the object is selected when the tree is computed (the most active of
  the word's objects first; the order at that place to figure in later).
- `interpret()` cannot be offered by whether its word has a tie, since the word is not yet
  seen; its need is that a `push()` can follow. What it does over a word with no tie is for
  the plan to state.
- Words are read left to right and pushed in sentence order. The derivation rules are the
  binary operators as the tree has them now: a rule's node over the two entries it reads,
  with no content of its own. A rule reads function then argument; subject, TransVerb
  stands the other way and is swapped first with the `swap` that exists. A wrong order is
  taught by the error, not forbidden by a need or a seat. "Join" is not a term.
- S is a verb phrase with no seat open, so "well-formed at `done`" is: no seat open.
- New in the plan, then: `push()` split from `interpret()`; `interpret()` before its
  `push()`; nothing replaced until the tree is computed; lessons no longer interpret a word
  as it arrives. The plan is to say where the code's rules do not read function then
  argument.

Not said by him, for the plan to set out as questions: how an open seat is held in
`STMChunks` and what `held`, `prefix`, `evaluate`, the needs and the bind menu make of it;
what happens to a formula with a seat open at `done`; how this meets the chooser's prefix
reading with seats (`TreeRead`); which of it item 1.3's design already fixes
(`doc/plans/2026-12-04-new-proposal-for-language.md`, the operation-mux spec, Sigma4); and
which existing categories and rules (an S rule, case flow, the closing sweep to one S) it
makes unnecessary.

**Alec directly, 2026-12-05.**

- "The three-rounds stuff is removed, dont preserve its legacy." So the stage's round
  ranges, `_stm_word_rounds`, `_stm_reduce_to_single_S`, the three-slots-a-word layout, the
  unused `kept` path and the tests that exist only for them go; nothing of them is kept
  behind a default.
- "Im not clear the test measures anything significant with No Look Chosen." and "we are
  test-heavy at this point." The budget-0 test was dropped; what stands in its place is one
  test of the ordinary VP composing by supplied, charged looks. Tests are not added for
  cases that show nothing.
- "Merge after step 3 so 1.3 is unblocked, if the remaining steps do not have substantial
  architecture changes." Step 3 is: the legacy above gone, and every operation charged to
  the budget. What remains after it (the loop for an input that is not a sentence; a look
  landing on what is not text) does change the architecture of attention: a walk whose
  units are not text, a chooser where there is no operation layer, one bank of every
  occurrence. It does not change the round of the loop or the grammar's stage, which is
  what item 1.3 builds on. He has been told this; the merge is the relaying session's.

- After being told that: "dont bother merging until after loops round and the grammars
  stage, then." Read here as: the merge waits until the work on the loop's round and the
  grammar's stage is finished (the legacy gone, every operation charged), which is step 3,
  and does not wait for the loop outside a sentence or the look on what is not text.

**Built after the rulings (2026-12-05).** `attentionBudget` 0 chooses no operation: no walk
is opened (`ModelAttention.stage_input`), so in `_run_sentence_word_bricks` no word arrives
and nothing is composed. The arrival by a word's number, which only budget 0 reached, is
removed with the `loop` flag of `word_step` and `packed_arrival`: an arrival deposits its
word and the close writes the sentence's end, each with no round, for every path. `Looks.run`
no longer takes that arrival. `test_math_chain`'s zero-budget test became
`test_the_ordinary_vp_composes_by_supplied_looks_that_are_charged`. On the hand-off's set,
the 28 files and the files that set budget 0, run a file at a time: 14 failures, 12 of them
failing the same way on the commit before, the other two being tests that vary
(`test_output_walk::test_answer_materialises…` and the `test_item12` one below).
`test_item17_looks.py` did not finish in 20 minutes on either commit while other runs
shared the machine; not traced. Left of the three rounds: the stage's `word_rounds` and
`closing_rounds`, `_stm_word_rounds`, `_stm_reduce_to_single_S`, the three-slots-a-word
layout, the `kept` trial that no caller makes, and `compose`'s unused `cached`.

**The older composition outside the loop removed (2026-12-05).** `_stm_word_rounds` and
`_stm_operation_step` are gone and `_stm_reduce_to_single_S` takes no rule: it reads the
root a forward with no sentence publishes, the oldest constituent as the STM stands, an
unfinished forest where more is held than the sentence's slots. The grammar's stage runs no
round unless the loop asks for one (`word_rounds` / `closing_rounds` not given means none),
so the pipeline outside a sentence needs no partial. Deleted as existing only for what went:
`test_item14_round_ranges.py`; `test_bounded_stm_fold`'s `test_sentence_end_reduces_toward_root`
and `test_closing_budget_is_fixed…`; `test_syntactic_order`'s `…zero_collapses_to_single_s`
and `…caps_parse_tree_depth`; `test_stm_relative_sentence_end_state`'s
`test_relative_sentence_reduces_to_depth_three`, `test_absolute_sentence_still_collapses_to_depth_one`
and `test_protect_depth_floor_one_is_byte_identical_to_no_arg`. The set a file at a time: 13
failures, none new against the commit before the budget change but three that vary from run
to run in both trees (`test_output_walk::test_answer_materialises…`, the `test_item12` one,
and `test_selected_relation_meaning::test_forward_anchor_capture_survives_text_and_grammar_changes`,
whose `member_cut` buffers differ between two runs). `test_item17_looks.py` is slow, not
hung: 16 minutes alone. Still left of the three rounds: the three-slots-a-word layout
(steps 2 to 5 of "Removing the three rounds a word"), the `kept` trial no caller makes,
`compose`'s unused `cached`, and three dead `_protect` computations in the per-word bodies.

**The program by column position removed (2026-12-05; step 2 of "Removing the three rounds a
word", first part).** `ReadingIndex.recorded_program`, `_derivation_program` and
`_derivation_targets` read each word's three columns and then the closing's. No code under
`bin/` called them: a sentence's program is `_parse_program`, ordered by the stamps
(`STMParse.program`). They are deleted; the measurement scripts and the tests that used them
as a tool call `_parse_program`. Deleted as built only on the position order:
`test_compose_records` (`test_retained_trial…`, `test_older_slot_unary…`,
`test_invalid_unary_position…`, `test_unknown_recorded_operation…`), `test_generation_budget`
(`test_recorded_derivation_keeps_full_capacity…`, `…fails_if_the_declared_geometry…`),
`test_sentence_journal::test_deep_sentence_derivation_preserves_exact_postorder`,
`test_item14_stm_tree::test_recorded_program_names_the_swapped_rule_by_its_action`, and the
old-against-new comparison inside `test_stm_parse::test_live_sentence_uses_heads…`. Still
reading the columns by position: `SentenceField.move_support`, `GrammarLessons.sentence`,
`_compose_round_owners`, `SentenceFork`, `compose_slots` and `SentenceCredit`,
`Language.operator_ceiling`, `bin/eval_nanochat_grammar.py`.

**The columns are the loop's rounds: built (2026-12-05).** The plan below is carried out,
with these differences and decisions, none of them ruled on by Alec but the first:

- *What bounds a repeated unary.* With the three rounds a word gone, a model that has
  learned no grammar reads one word and then takes a unary on every round until its turns
  are spent (`ask` or `non`; with those down, `lift` and `lower_unary` in turn, which undo
  one another and are not declared inverses). Alec, 2026-12-05: "Babies babble. Repeated
  unaries are part of the learning process. We expect longer training, and gradual
  introduction of the grammar ( negation and ask are not important until we have a basic
  understanding). Please store the order in which operations are learned with the
  Assessment tool. Tests are allowed to bypass that order if they wish to test specified
  operators as a unit test instead of child development." So no bar is added. The order is
  the chart's `opens` (`data/lessons/age-chart.json`), read by `Assessment.operator_order`;
  every operator but `attend`, `done`, the fragments and the delimiters is opened by one
  row. **The ages I gave the operators that had none are my draft, for his review:** 1.75
  `verb`, `swap`, `compound`; 2.0 `ask`, `query`, `not`, `modifier`; 2.5 `preposition`,
  `part`, `whole`; 2.75 `intersection`, `union`, `next`; 3.0 `subtract`, `isTrue`, `exist`,
  `isPart`, `isEqual`; 3.75 `non`, `lift`, `lower_unary`, `sign`, `define`; 4.5 `implies`,
  `change`, `multiply`, `divide`, `infer`, `intuit`. The default `rulesAvailable` is still
  `* -done`, and `data/MM_education.xml` does not set it, so the order acts on no training
  run yet: to introduce the grammar gradually the education's configuration must start
  with fewer operators. Not changed; it is his run.
- *Tests on a model with no grammar learned* name their operators
  (`test_item18_expect.READING`: every operator but `done` and the unaries):
  `test_item14_one_step` (two tests) and `test_item135_sentence_loop` (three).
- *Measured on that fixture* ("alpha gamma beta", budget 32, four sentences a pass, lr
  .003, every operator but `done` running): untaught, 1 look and 31 unaries, four units
  unread; after 5 passes every unit read and 27 rules; after 10 passes 2 rules and 30
  looks; from 20 passes to 40 no rule, 32 looks, two units unread. `operator.application`
  is 32.0 at every pass: each round is charged the same and, with `done` not running, a
  row spends all its turns, so the charge cannot tell a unary from a look or from stopping.
- *Measured again with `done` running and charged* (2026-12-05, commit `ee653410c9`, the
  same fixture and teaching, operators `*`, four fresh models, greedy path; five units:
  three words and two spaces). Untaught, a row reads one or all units and takes rules to
  the budget (`operator.application` 33, cost about 38). In the two models that reached 40
  passes the row, from pass 15 on, takes `done` after one to three looks with two to four
  units unread and turns left (`operator.application` 2 to 4, cost 2.2 to 4.2), and stays
  there. One model at pass 5 read every unit and took `done` at once (five looks, `done`,
  cost 7.05). The answer's part of the cost was 0 at every measurement, and
  `compose.not_trying` 0: nothing in this lesson's cost is higher for a word left unread,
  so the charge teaches the row to stop early, not to read. The control (`* -done`) is as
  before: 32 looks, no rule, two units unread from pass 5, cost about 33.
  **Two of the four `*` models stopped in training before pass 10** with `OverflowError:
  all constructed sentence trials are still retained` (`bin/SentenceStrata.py`, reached
  from `Models._program_entries` under `_capture_reading_programs`); the control did not.
  Not traced.
  **Alec, 2026-12-05, asked what in the loss should make an unread word cost more than the
  turn it takes to read it:** "Let's assume the operators have a cost of -1. The the reward
  for a correct guess has to be greater than the maximal number or words permitted." The
  relaying session's reading, not his words: each operation costs one unit and the reward
  for a correct answer (equally, the error of a wrong one) is larger than the most a
  sentence's operations can cost, so any path that answers rightly is cheaper than any that
  does not; the bound that does the work is the most operations a row can take
  (`Language.operator_ceiling`), not the count of words, and the weight is derived from
  `operatorCost` and that ceiling, no hand constant. Told to him as read that way; built to
  the operations bound unless he corrects it. Not built yet: the answer's part was 0 in the
  measurement above, so why it is 0 there is traced first.
  *The overflow, traced as far as a stopping point allowed (2026-12-05).* No test of the
  suite fails with it in any whole-suite run, `main` included. A second probe did not
  reproduce it in 7 models (six of 15 passes). Established: in sentences where a path took
  `done` early a trial store was captured and never released; in `_clause_end_state`
  (`bin/Models.py`) a row with no clause and no location reaches `continue` before
  `strata.release_trials(b)`. In the second probe those stores were dead by the next
  capture. Hypothesis, not shown: the first probe kept every finished `Path` between
  measurements and so held an unreleased tree's store; the skipped release is then the
  defect and the probe the holder. No fix is committed. The second probe once stopped with
  `RuntimeError: identity map requires finite coordinates in [0, 1]` (`bin/Layers.py:192`,
  from `Language._stacked_reduced`), not traced. What is left to fix after the merge is
  written for another agent in `doc/plans/handoff/2026-12-05-item1-4-for-codex.md`.
  **Why the answer's part was 0, traced (2026-12-05).** That fixture supplies no answer:
  `test_item18_expect.lesson` sets `has_supervised_outputs` False, and `WholePaths.output`
  returns at once where it is False, so no output ran on any path. With the echo answer
  supplied (`test_item14_single_output.supervise`, the sentence said back) every path
  outputs and the answer's error is between 0.03 and 0.99 (untaught cut): it is one less a
  match (`SentenceField.answer_charge`), so it is at most 1, the cost of one operator.
  Built on that: `WholePaths.answer_part` holds the answer's error times MAX_N in a path's
  cost (`SentenceCredit.components`, the comparison that keeps a path); the error's own
  term and gradient are not scaled (decided without a ruling).
  **Alec's proposal, 2026-12-05 (not built; he sees these answers first):** "The problem
  you are facing may be related to never calling output. If the output is an MSE over
  content and location (as for reconstruction), then no output can be treated as an
  all-zeros output; since we won't have the gradient for that, maybe we need to force a
  call to output in cases where it has not been called, in order to let the gradient from
  that error teach the network?" What the code does today, read on 2026-12-05:
  1. *`output` is not a choice of the loop.* A round's menu is `attend`, a fragment, a
     compose rule or `done` (`LanguageSpace.choose_look`, `bin/Language.py:7040`). The
     answer is made after the loop by the pipeline, once for every path, wherever the data
     has supervised outputs (`WholePaths.finish` calls `WholePaths.output`,
     `bin/WholePaths.py:134-159`). `output` is declared in two other places: a generate
     operator, the action of the output walk that emits one terminal, admitted where
     `language.runs('output')` (`bin/Generative.py:780`, `bin/Models.py:13678`); and a
     thought rule `output.thought` (`data/complete.grammar:230`), which the closing thought
     may take (`bin/ThoughtClosing.py:159`). Where no generate rule and no thought operator
     runs the answer is one reversal of the field at `done` (`Output.single_output`), with
     no choice in it.
  2. *A path that makes no bytes, with an answer supplied,* is scored against nothing:
     `_output_target_cost` charges the answer against an empty put-back
     (`bin/Models.py:10256-10260`), which is the error 1, the whole of the wanted content
     unmatched: the all-zeros reading he describes. The zeros are a constant, so no
     gradient reaches the model from it. Where no answer is supplied the term is absent.
  3. *In the measurement above no path output,* because no answer was supplied; in the
     probe with the echo answer every path output. So his diagnosis is not the cause
     there (with an answer, the cause is an error of at most 1 against operators at 1
     each, which the scaling addresses), but it applies once `output` is an operator a
     row can decline (item 5).
  4. *What forcing could mean, once `output` is on the loop's menu* (choices, none picked):
     (a) forced at a row's last action before `done`, as `done` is, and charged as a
     chosen one: every path then has an answer and a gradient from its error, and nothing
     distinguishes choosing `output` from being forced to it, so the chooser learns when
     to stop reading but not that `output` is worth taking; (b) forced as in (a) but only
     the forced one pays more (a charge for not having called it, `not_trying`'s kind),
     which gives the choice a reason and needs that charge's size derived; (c) not forced,
     silence scored as the all-zeros output at its full error times MAX_N, with "points
     for trying" (his words of 2026-12-03) as a graded term on the probability of
     `output`, as `not_trying` is graded on `done`: a gradient without a forced call;
     (d) forced only while `output` has not opened in the order of learning, and a choice
     after. Today's pipeline is (a) without the operator: the output always runs and
     costs nothing.
  **Alec's ruling on those choices, 2026-12-05:** "Calling output if it has not been
  called has an extra operator cost. But it is the only way to emit behavioral sequences."
  That is (b) with the size settled, as the relaying session reads it: the forced `output`
  pays one more `operatorCost` than a chosen one, and the unchosen answer after the loop
  goes. It belongs to the step that puts `output` on the menu, and is written there
  (`doc/plans/2026-12-05-item1-4-loop-for-non-sentence-input.md`, step 7; hand-off item
  5). Not built. On silence, Alec the same day: "Silence scored as all zeros is great, but
  where would that error be introduced if not in the output layer?" So silence as zeros
  stays as a meaning and moves into the output layer, which the forced call runs on every
  path with a gradient; only the constant empty answer written outside the layer
  (`bin/Models.py:10256-10260`) goes, and only if the forced call makes it unreachable.
  **A design note from Alec on `output` as a pop, 2026-12-05 (not built):** "Before we were building the tree by writing operators and push()ing words that we
found. The execution of that WFF is thought, pop()ing words in order. That will reduce the
tree to an M0 or M1. So if words happen as that pushing and popping (which makes it a FIFO
instead of a stack), perhaps we can model output() as something that does a pop(), but that
executes it on the output network rather than the thought network."
  The reading of it and five questions for him are in the push/interpret plan, section 4a
  (`doc/plans/2026-12-05-item1-4-push-and-interpret.md`), with a pointer in step 7 of the
  non-sentence plan.
  **Alec, later on 2026-12-05, tentative, putting the ruling on the forced output's extra
  cost under revision:** "So if we have a pop() to think and an output() to act, we should have a drop() just to
do nothing (any forced output on that would be zeros). It might be better not to have a
cost for output, and let the network learn that calling output reduces error. Because
output should be optional; meditation, for example, should reward observation without
output." The reading
  of it (`pop()` to think, `output()` to act, `drop()` to do nothing; no cost on
  `output()`) and five questions for him are in the push/interpret plan, section 4a.
  Earlier the same day, his hypothesis: "My guess is that the architecture will learn to
  differentiate actions from thoughts, and route them accordingly." Not built.
- *A bar on a unary over its own node* (not built) would wrongly exclude `lift` over `lift`
  and `lower_unary` over `lower_unary`, each one order further. It would cost nothing for
  `non` (it withholds both poles and keeps the operand, so a second changes nothing; it is
  not negation, which is `not` and is barred after itself already), `ask` and `sign` (the
  value stands). `interpret` over `interpret` is not traced.
- `syntacticOrder` is kept as the most closing rounds a row takes (0: the budget alone).
  The old cap of twice the STM capacity is gone.
- `rounds_left` handed to the choice is the row's turns left; the deadline and `stranded`
  compare with that.
- The trace is `attentionBudget` columns wide (the close takes no round), not one more.
- The journal's map from trace columns to a sentence's frames is removed
  (`_sentence_journal_layout`, `_choice_journal_columns`): the frames stand at the columns.
- `GrammarLessons.sentence` replays the columns in order and pushes the words, in the
  order they arrived, until the stack has the depth each round recorded.
- `Language.operator_ceiling` is `max(rounds, words) + trips`; MAX_N follows it.
- `bin/eval_nanochat_grammar.py`: a rule is the closing's where it was applied after the
  row's last word arrived.
- `SentenceFork`: a waiting departure is found by its column; `pending`, `phase` removed.

**Alec's answers to five questions of the push/interpret plan (2026-12-05, to the session
that took the work over; the questions are numbered as in section 5 of
`doc/plans/2026-12-05-item1-4-push-and-interpret.md`).** His words, each after the question
as it was put to him:

- Question 8 ("Is a path charged one operatorCost for each round taken, whether or not the
  round's operator applied?"): "if the chooser can choose an unsuccessful operation, it
  needs to see the penalty for doing so, otherwise it won't learn."
- Question 3 ("does a look not followed by push leave its word unread and open to a later
  look?"): "Let's be clear; attend() brings in about 100 percepts, that are available as
  input to the chooser (and push() also). So that's a buffer that gets replaced with every
  look, and it's a subset of the input (for most inputs when part/whole space is large)."
- Question 15 ("is it acceptable as babbling that an untaught row reads words and pushes
  none, and that a supplied reading must supply each push?"): "Attend() is just just
  looking in a different place, selecting different input, it does not result in writing
  to stm via push(), writing to cognition by pop(), or writing to action by output()."
- Question 10 ("does attentionBudget stay at 32 or rise to 64, now that a word costs two
  or three turns?"): "Cane be 64, no problem:"
- Question 11 ("does push open at age 1.5 with interpret, or from the start beside
  attend?"): "Presumably push and output are necessary in the model where both thought an
  action follow from STM"

My reading, which is mine and not his:

- 8: every round taken is charged one `operatorCost`, a round whose operator applied
  nothing included. Step 1 of the plan as written.
- 3: a look writes nothing and marks nothing read. What it leaves is one buffer of the
  percepts it brought in (the rows a look keeps are bounded by `attendedPercepts`, 256 at the default in
  `data/model.xml`, where he says about 100), which the chooser and
  `push()` read and which the next look replaces. So a word looked at and not pushed can be
  looked at again, and what `push()` puts on the tree is what the buffer holds at that
  round: the plan's "pending unit" is this buffer. Not said by him: whether a look's
  percepts are still kept in a `LOOK` chunk of STM as today, since by his answer to 15
  `attend()` does not write to STM. Asked.
- 15: yes. A row that only looks has written nothing anywhere, and that is what looking
  is. Three writes are named, each by its own operator: `push()` to STM, `pop()` to
  cognition, `output()` to action. A supplied reading therefore supplies each `push`.
- 10: the default `attentionBudget` becomes 64 in `data/model.xml` and `data/model.xsd`.
- 11: `push` is needed as early as `output` is, since both thought and action are fed
  from STM. I read this as `push` opening in the chart's first row, with `output` at age
  1.0, not at 1.5 with `interpret`. Asked, since he did not name an age.

**Whether attending registers in STM (Alec, 2026-12-05, after the answers above).** His
words: "Both of these questions can be determined from psychological studies. `push` opens
in the age chart whenever STM becomes operative, and we only need push() if attend() does
not automatically write to STM. So, my question for psychological literature: Is attend()
something which always registers something in STM? * If so, there is no push(). In this
case, we will want to pop() to forget (lets assume the FIFO can be emptied at its head by
either thought() (was pop) or action() (was output). * If not, we need to push() things
onto STM. Then there is no (less?) need for pop()." and "As to what age something happens
at, that is not my decision, that comes from studies of infant behavior." Told the answer
below, he said: "Great. Lets write this".

The answer given him: no, attending does not by itself register an item in STM, so
`push()` is needed. Each reference was checked on 2026-12-05 against a publisher's or
index's record or abstract found by search (title, authors, journal, volume, pages); none
was read in full, and the two marked "secondary" were checked only through later papers
that describe them.

- Sperling, G. (1960). The information available in brief visual presentations.
  *Psychological Monographs: General and Applied*, 74, 1-29. More is seen than can be
  reported; only the cued part is transferred from a large short-lived store. (Secondary.)
- Chun, M. M., & Potter, M. C. (1995). A two-stage model for multiple target detection in
  rapid serial visual presentation. *Journal of Experimental Psychology: Human Perception
  and Performance*, 21(1), 109-127. Detection first, then a capacity-limited consolidation
  into a store that lasts. (Secondary.)
- Jolicoeur, P., & Dell'Acqua, R. (1998). The demonstration of short-term consolidation.
  *Cognitive Psychology*, 36(2), 138-202. doi:10.1006/cogp.1998.0684. Encoding into STM is
  a process of its own, limited in capacity; where it is not engaged no STM trace is made.
- Chen, H., & Wyble, B. (2015). Amnesia for object attributes: Failure to report attended
  information that had just reached conscious awareness. *Psychological Science*, 26(2),
  203-210. An attribute used to find a target cannot be reported on a surprise question.
  Their follow-up (2016, *Journal of Experimental Psychology: Human Perception and
  Performance*, 42(2), "Attribute amnesia reflects a lack of memory consolidation for
  attended information") finds the effect nearly gone once the item must be held.
- Against it in part: Marshall, L., & Bays, P. M. (2013). Obligatory encoding of
  task-irrelevant features depletes working memory resources. *Journal of Vision*,
  13(2):21, 1-13. doi:10.1167/13.2.21. Once an object is encoded its irrelevant features
  are encoded too, automatically; maintaining them is voluntary.
- On the age: Ross-Sheehy, S., Oakes, L. M., & Luck, S. J. (2003). The development of
  visual short-term memory capacity in infants. *Child Development*. As later papers
  describe it: one item held at 4 to 6 months, several by 8 to 10 months. (Secondary; its
  volume and pages were not checked.)

What follows, my reading and not his words: `push()` is a chosen operator; `attend()`
replaces the look buffer and writes nothing to STM, so the look's percepts are carried in
the loop's state and not in a `LOOK` chunk of STM; what `push()` writes is the whole
attended object; letting go is voluntary too, which leaves `drop()` a place though the
need for `pop()` as forgetting is less; STM is operative well before the chart's age 1.0,
so `push` opens in the chart's first row. In his message he calls the two ways of emptying
the FIFO's head `thought()` ("was pop") and `action()` ("was output"); whether those are
to be the operators' names is not asked yet.

**Where this conversation stopped (2026-12-05), and what comes next.** Alec closed the
three item 1.4 conversations of 2026-12-04 and 12-05 with a check-in on `main`, so that
item 1.4 and item 1.3 go on in parallel. Two paragraphs, as he asked.

*For the Claude session that continues item 1.4.* The loop's round and the grammar's stage
are on `main`: one loop, one menu, a rule written at its round, `done` forced and charged,
the answer's error above the operators' cost, and the legacy of the three rounds removed
(see "Legacy cleanup" below for what is left and why). The next work is the push/interpret
plan (`doc/plans/2026-12-05-item1-4-push-and-interpret.md`), whose steps 1 and 2 Alec's
answers above unblock: step 1, a path pays one `operatorCost` for each round taken; step
2, `push` is an action of the round and the look's inner `interpret` and `interpretBias`
go, with the look's buffer in the loop's state, `attentionBudget` 64 in `data/model.xml`
and `data/model.xsd`, and `push` in the first row of `data/lessons/age-chart.json`. Still
his to answer before the later steps: questions 1, 2, 4, 5, 6, 7, 9, 12, 13 and 14 of that
plan, (a) to (j) of its section 4a, and the questions of the two sibling plans. Nothing of
steps 1 or 2 is coded.

*For Codex.* Your brief is `doc/plans/handoff/2026-12-05-item1-4-for-codex.md` and it
stands; its section 3.0 is the list of 25 tests that fail at `4aae5c446a` and pass on the
`main` baseline. Since it was written the legacy cleanup changed `bin/SentenceLooks.py` (`_read_round`, `_step_round` and `_choose_round` take
every argument, `_look_interpret_and_spread` takes no `anticipated`, the walk state has no
`regions`, `narrow_fn` or `look_interpret_fn`) and removed three unused `_protect` blocks
in `bin/Models.py`. Cut your branch from `main` at this check-in. The failing tests of
your sections 3.2 to 3.4 are yours; the plans, the age chart, `push()`, `interpret()` and
`output` are not.

**Legacy cleanup (2026-12-05, on Alec's word: "You can do legacy cleanup.").** Removed, with
no change meant to any result:

- `bin/SentenceLooks.py`: `_read_round`, `_step_round` and `_choose_round` took a round the
  loop had not scheduled (`scheduled is None`, `slots=None`), which no caller made since
  `Looks._advance_round` went. Those branches are gone: the round's own choice inside
  `_read_round`, the host read `bool(rows.any())`, the writes to the concept delay buffers
  at a look, `write_look` and `at_look` inside the round (both are made after the loop),
  and `stage_costs` without its measures. `_look_interpret_and_spread` no longer takes
  `anticipated`: the loop measures its look credit before it.
- The same file: the hooks that called item 1.2's four compiled look regions, which only
  that path reached (`regions`, `narrow_fn`, `look_interpret_fn`, `compiling` of the walk
  state; the prelude under `if regions:`; `_core_fn` to `forecasts.after_look`). Decided
  by me, not ruled on: I took his ruling of 2026-12-04, as this file records it above
  (compiled sentence regions may be lost to the one loop and ported back; not his words),
  to cover removing uncalled hooks. The regions are still built, and
  `doc/plans/handoff/2026-12-04-item1-2-from-item1-4.md` section 1 says what went and
  where to read it.
- `bin/Models.py`: the three `_protect` computations of the per-word bodies, whose result
  nothing read, and the comment that described them.

Tested on ArborStudio (the working tree exported, the set of "Picking this up" with
`test_item135_look_history`, `test_native_attention_field` and `test_math_chain`, ten
workers): 472 passed, 13 failed. Eight of the 13 are on the lists of the Codex brief or of
"Failing, with what is known". Three were `test_item14_unit_delay`, whose stub of
`_look_interpret_and_spread` read `request` by position; the stub reads the new position
(no assertion changed) and the file passes. `test_whole_paths::test_kept_verbal_output…`
failed once (`One of the differentiated Tensors does not require grad`) and passed when run
again, on this tree and on the head before it. `test_item17_looks::test_30_33a_35_36_42…`
(`assert [0] == [0, 2]`) fails the same way on the head before the cleanup (`18c60b6796`)
and passed in the whole-suite run at `4aae5c446a`; not traced, and not on Codex's list.

Left, each waiting on something:

- `_peer_stage_c` (`bin/Models.py`) still reads a word's rounds as the trace's columns
  `3 * word + 0..2`. It belongs to `_run_peer_word_pipeline`, one of the three word
  carriers that take no loop; whether those go is question 2 of
  `doc/plans/2026-12-05-item1-4-loop-for-non-sentence-input.md`.
- `OccurrenceCredit.observe` (`bin/LookForecast.py`) has no caller under `bin/` now; it is
  beside the region `occurrence_credit_observe`, which step 2 of the item 1.2 note
  decides.
- The docstring of `test_item14_loop_takes_rules::test_outside_a_sentence_no_compose_rule_is_taken`
  (step 1 of the same plan changes that test).

**The columns become the loop's rounds: plan (2026-12-05, not built).** Two layouts of one
slab cannot stand together, so this is one change. Found while reading: a row's trace holds
one sentence at a time (`_compose_round_owners` gives every active word sentence 0, and the
frames are trained and discarded at each ending), which makes the new layout simple.

- The trace is `attentionBudget + 1` columns wide (a column for each turn and one for the
  close), in place of `3 * width + closing_width * width` (`required_trace_width`,
  `bin/Models.py` about 22758). Column = the loop's round (`rounds.turn`) in that row.
- The loop (`SentenceLooks`, about 690 to 709 and 950 to 957) drops `word_at`, `used`,
  `closed` and the test of a free slot; it hands `packed_round` and `packed_legal` the
  round's column. A row with a turn left has a column.
- `stage_cs_lang`: the slot of a round is the column handed to it, in place of
  `3 * index + round` and `3 * width + group * closing_width + round` (about 23269, 23656,
  23687, 23774, 23784, 23875, 23886); `word_rounds` / `closing_rounds` become one `round`
  (a column, or none) with `at_close` saying which kind; the loops over a word's and the
  closing's rounds become one step; `closing_budget` and `closing_width` go.
- `_sentence_journal_layout`: a frame for each column, the identity.
- `_compose_round_owners`: every column of a row with a word is sentence 0.
- `SentenceFork` (195, 220): whether a waiting slot is the closing's is kept with the slot,
  not read from `slot >= 3 * width`; the reservoir keeps the round.
- `SentenceField.move_support` (`bin/SentenceAttention.py` 161, 171): the window it moves is
  the one column of the round.
- `GrammarLessons.sentence` and its caller (`bin/Models.py` about 20655): to be read; a
  lesson names rules by a word's place and the closing's, and must name them by order.
- `rounds_left` handed to the choice is the row's turns left (`walk.limit` less the round).
  Open: the closing's deadline and `stranded` compare that number with what the tree must
  still reduce.
- `Language.operator_ceiling`: MAX_O loses `3 * words + 2 * slots`; every operator is a
  round, so the rounds' term covers them. This moves MAX_N, which is derived from it.
- `bin/eval_nanochat_grammar.py` 590: counts "online" and "closing" rules by column range;
  to count by whether words were left when the rule was taken.
- Tests that state columns by `3 * word` will need the round instead; not yet listed.

**Whole suite.** The recorder run is the first whole-suite run on the branch: 7633 passed,
137 failed, 1 error, in 2 h 16 min. It ran with the recorder plugin (which is known to
break `test_medium_term_memory::test_complete_forward_body…[False]`) and there is no
whole-suite run of the baseline to compare, so the 137 are not attributed. Most by file:
`test_ltm_consolidation` 9, `test_prior_stm_symbol_peer` 5, then 4 each in
`test_thought_infer`, `test_stm_push_compile`, `test_item18_trust`, `test_grammar_separator`.

**Steps 1 and 2 of the push/interpret plan: built (2026-12-05).** Step 1 is commit
`e1d3a135f2`: a path pays one `operatorCost` for each round its loop took and for its
`done` (`WholePaths.operator_count`, `SentenceLooks.LoopOperators(rounds, dones,
first_done)`). Step 2 is the commit after the merge of Codex's `origin/item1-4`
(`doc/plans/handoff/2026-12-05-item1-4-debugging-results.md`). What step 2 is:

- `push` is the last action of the round's one choice (`OperationSelectionLayer.choose_look`,
  after attend, done, each fragment and the rules), offered where the row's buffer holds a
  unit and the tree has room (`Looks._choose_round`, `STMChunks.room`), with its own row of
  the needs table (`NEED_PENDING`) and its own writes (`PUSH_WRITES`).
- The look's buffer (`SentenceLooks.LookBuffer`: unit, percepts, activity, fragment) is in
  the loop's state. A look writes nothing to STM and marks nothing read; the next look
  replaces the buffer. `Looks._push` marks the unit read, runs the grammar's arrival, holds
  the look's percepts in the leaf's chunk (`STMChunks.hold`) and lowers the word in the bank.
- Gone, with no legacy: `interpretBias` (`data/model.xml`, `data/model.xsd`,
  `doc/Params.md`), `choose_interpret`, `interpret_at_look`, the `LOOK` chunk
  (`Memory.STMChunks.LOOK`), `Looks._keep_look`, `Looks._replay_options`,
  `test/test_interpret_bias.py`.
- `attentionBudget` is 64; `push` opens in the first row of `data/lessons/age-chart.json`;
  `Assessment.ECHO_OPERATORS` is `attend`, `push`, `done`.
- Two new tests, `test_item14_single_output::test_j_…` and `test_k_…`: a look and its push
  leave one leaf at the end of the vine with the look's percepts in its chunk; a look with
  no push leaves the tree empty and the unit unread.

The plan's check of step 2, run 2026-12-06: "This is Felix" read on the small model of the
looks' tests with the taught cut, the same weights and the same cut loaded on both commits,
the looks supplied in source order and every round supplied (before, at `e1d3a135f2`: look,
look, look, `done`, with `attend interpret` running; after: look, `push`, look, `push`, look,
`push`, `done`, with `attend push` running). The tree at `done` is equal: depth 3, three
leaves on the vine with no children, the leaves' values and the percepts in their chunks
equal bit for bit. The field at `done` is not compared: it changes by design (below). Not
run on the ladder or compiled.

Decisions made while building it, mine and not Alec's, each to be undone if he says so:

- Step 3 of the plan (the fork's `interpret_round` departure) is in the same commit: its
  readers read decision columns that step 2 removes, so the suite could not pass between.
- A supplied reading supplies where each look goes and nothing else. I had the loop push
  the unit after each supplied look; Alec (2026-12-05): "You are basically saying that
  following attend(), you force the call to push() that is not learning, that is doing
  the models job." It is removed. `push` is the chooser's at every round; a test of a
  later operator may supply it in the test only (`reading_fixtures.push_where_offered`).
- The field at `done` (`Looks.field_at_done`) reads what STM holds, so it now holds the
  leaves pushed and nothing else: the opening's look and a look not pushed are not in it. A
  path that pushes nothing answers from an empty field. This follows from "attend() … does
  not result in writing to stm", and it changes what an untaught model's single output
  reads; the tests that counted the opening's slot are restated.
- The arrival places only a word already marked read, so `push` marks the unit read before
  the arrival runs.
- A delimiter is read at its look and its `descended` is set there; it is never a unit to
  push.
- The plan's second new test names "a `LOOK` chunk"; there is none now, so the test checks
  an empty tree.
- Codex's fixtures that name `attend interpret` name `attend push interpret`.
- `Assessment`'s attention label stays `interpreted` (`data/assessment/known_probe.json`
  reads it).

Found on the way: `test_item14_not_trying::test_e_the_gradient_reaches_the_compose_chooser_and_lowers_done`
fails about three runs in eight at `0fdd102b7c` and after step 1 alike (its margin is about
6e-6); not caused by either step, not fixed.

**Output, two clarifications (Alec directly, 2026-12-05, during step 2 of the push/interpret
plan; recorded, nothing built).** His words:

"One is that multiple actions on the intensity output paint one stroke at a time, over the
existing surface. So the error function grades all of them together."

"The other is that Attend can look over both text and intensity (they have a .where in
3-space on the x or z axes). As a result of that comprehension, both reconstruction and
output should use the .where to determine where the reconstruction or output is going. This
is a prerequisite for the first."

They bear on section 4a of `doc/plans/2026-12-05-item1-4-push-and-interpret.md` (`output`)
and on the sibling plan of a look on non-text. My reading, not his words: the order is the
second and then the first, that is, a look's `.where` places what reconstruction and output
write before several outputs are graded as one surface.

## Host reads left in a sentence's path

- The thought episode (item 6 above).
- `bin/SentenceLooks.py`, after the loop: `int(walk.history.turn)`,
  `int(self._compose_rounds.turn)` and `.nonzero().tolist()`. (`_read_round`'s
  `bool(rows.any())` went with the legacy cleanup of 2026-12-05; `_arrive` went earlier.)

## Failing tests, with causes

On the branch only:

- `test_item14_unmuxed_read::test_2_a_words_symbol_returns_its_rows_and_no_others` ("no row
  of a form found only in another word"). It passes with the D5 patch applied, so it fails
  on the old eager `step()` path. Not checked on `main`.

On `main` and the branch:

- `test_item18_expect::test_81_expectation_restores_the_omitted_native_word`: after the
  readings meant to create them, the second word has no concept row
  (`concept_rows[0, 1]` is -1). Why the row is not made is not traced.
- `test_operators_final_b.py::test_forced_not_and_or_descend_and_snapshot_certificate`: one
  assertion is left (2026-12-06). Its fixture now supplies the whole reading in the test: each
  look, the `push` of each word, disjunction once at its own column, then `done`, with the
  taught cut. The four sentences are read back, the tree is two leaves under one disjunction
  node, the node's value is the root and recomposing the two leaves gives it exactly, and
  the cost identity holds. What fails is `max(residual) < 1e-12`: 1.5e-3, 6.5e-4, 1.8e-4 and
  0 on the four rows. The residual composes the two codes the decoder picks from the primed
  bank and compares with the root. For a word MTM has nominated ("hello", "world") the bank's
  code holds values in the context band (columns 128 to 138, about 0.01 to 0.02) and the
  leaf on the tree holds zeros there; for the others both are equal. The leaf is
  `Interpretation.activate(word_atoms, activation, evidence=leaf_evidence)`
  (`bin/Models.py`, the word's deposit), the bank's code is the codebook row. The leaf's
  zeros there are the same before step 2 (`e1d3a135f2`, where the row was read as one unit
  and the residual was 4.6, 3.2 and 2.9). Which of the two is right is Alec's: whether a
  word's leaf carries its concept's context code at the push, or the tree reads it later.
- `test_item17_reading_memory.py::test_looks_extend_one_head_and_commit_it_once`:
  `TypeError: 'NoneType' object is not subscriptable` at test line 131, seen when the item
  1.7 files run in order. Not traced.
- `test_item12_optimization::test_step4_cross_brick_memory_carries_across_successive_bricks`
  passes or fails from run to run (one situation reference where two are expected), before
  and after the budget-0 change. Not traced.
- `ConceptRowCapacityError: concept order 2 capacity exhausted`, now and then, in unseeded
  fixtures. Not proven.
- Training `data/BasicModel.xml` on the math corpus stops at the fourth brick:
  `RuntimeError: more things present at a look than architecture.candidateThings`
  (`bin/CandidateGrowth.py:445`).
- The two xfails in `test_item17_looks.py` carry Alec's reasons.

Repaired on `main` in this stretch: Sigma reads by index (a look keeps about 21 MiB),
`priority_spread`, the chooser's first layer joined again, the place and time bands zero
when a reading gives none, certificate (c) of item 1.7 narrowed to entries stated at a
class's making, and two test stand-ins given `arrival_count`.

## Questions for Alec

1. **One stored code twice is no decomposition of a one-code parent** (built with step 2 of
   the push/interpret plan, my decision, to be undone if Alec says so). `test_output_walk`'s
   recall test failed three runs in six before step 2: the bank holds a word's word snapshot
   and its object snapshot, which differ in about ten form dimensions, and Synthesize or
   Change of the object snapshot with itself lands on the word within the decoder's
   tolerance (1e-8), so the walk emitted the word twice. `LanguageSpace.decoder_eligibility`
   now counts no progress where the parent is one terminal code and the two children are the
   same stored code. The test passed twenty runs in twenty after it. The earlier choice
   (stop the second mint, or this rule) is settled this way; the second mint still happens.
2. **The reverse under aligned binding:** on the branch, `reverseReconstruct`
   (`bin/Models.py`, about line 9097) is not taken when binding is aligned and no conceptual
   field is open. It returns `(None, None)` and charges no cost, so `runBatch` records a
   reverse loss of 0, `reconstructModalities` returns no input, and direct callers
   (`bin/recon_bench.py`, four test files) get `None`. Keep the skip, or open a field for the
   reverse.
3. **"Concepts" in `bind`:** built as the concepts the words resolve to, not the symbols
   lit at the moment.
4. **Certificate (c):** the reading in §9.17.5.19 (the signature bounds what an operator
   changes; a class may grow other entries) is marked to be confirmed. Two details: does a
   write count as inside the signature only on the `_argout` concepts or also on their
   members; and should an entry made at a class's making be one of that class's own
   arguments, or any declared argument as the test accepts now.
5. **What teaches `done` to an untaught model.**
6. **About 7.8 MiB a look** is still kept in `SparsePiLDU.w` index rebuilds.
7. **What the `attentionBudget` 0 control is.** Supplied looks make it publish a reading,
   charge looks and carry the request read, against what its test asserts (see
   "`attentionBudget` 0 with supplied looks"). Either the test's "no attention is spent"
   changes to "no look is chosen", with a ruling on charging and on the request read; or
   the control keeps arriving without looks and the three rounds inside an arrival stay for
   it; or the configuration goes. Also its turn limit.
8. **A model with no operation layer** has no chooser. What chooses attend, output and done
   for it when the one loop runs for an input that is not a sentence of words.

