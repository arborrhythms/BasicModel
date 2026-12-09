# Item 1.4: failures to fix after the single-stage merge (for Codex, 2026-12-05)

This file stands alone. It tells an agent that has seen none of the work what the branch
`item1-4-single-stage` changed, how to run tests, which tests it broke, what binds a fix,
and what is not yours to do. The long record is
`doc/plans/handoff/2026-12-04-item1-4-handoff.md`; read it only where this file points.

## 1. What the branch changed

Before, a sentence's words were composed in two places: a compose loop of looks, and three
compose rounds run inside each word's arrival, with more rounds at the close. Now there is
one loop, `Looks._run_compose_loop` (`bin/SentenceAttends.py`). At each round a row takes one
operator from one menu (`LanguageSpace.choose_look`, `bin/Language.py`): a look (`attend` or
a fragment), a compose rule, or `done`. Nothing is composed outside that loop. A rule is
written at the column of the loop's round (the trace is `attentionBudget` columns wide; the
three slots a word and the closing's slots are gone). A row's rounds end by `done` and by
nothing else; `done` is forced at a row's last action and is charged as an operator on every
path. With `attentionBudget` 0 no operation is chosen and no word arrives. In a path's cost
the answer's error stands times MAX_N (`WholePaths.answer_part`), so a right answer after
every operator costs less than a wrong one after one.

The commits, oldest first (all on `item1-4-single-stage` after `c2da3aab78`):

| Commit | What |
|---|---|
| `abdfd394e9`, `d9da9d2cf4`, `5804466df9` | the loop takes the compose rules from the one menu |
| `a23c0c60aa` | a row's rounds end by `done`, forced at its last action |
| `20a22dfef2`, `5d123aa31d` | every model reads through the one loop; no round outside a sentence |
| `dfac023728` | `attentionBudget` 0 chooses no operation; no arrival outside the loop |
| `325ed0c971`, `c882d847f2` | no composition outside the loop; the program ordered by column position removed |
| `83c0b850c2` | a rule is written at the loop's round; the three slots a word are gone |
| `ee653410c9` | `done` is charged as an operator on every path |
| `dbcced6b65`, `384faa8f4d` … `4aae5c446a` | tests name their operators; one detach in `bin/SentenceAttends.py` |
| `eab9cfa80b` | the answer's error times MAX_N in a path's cost |

**The consequence that explains most failures.** A model that has learned no grammar and is
offered every operator "babbles": it reads one word and then takes a unary (or `bind`,
`swap`, a marker) on every remaining round until its 32 turns are spent. Before, three
rounds a word bounded this. Alec's ruling (2026-12-05): "Babies babble. Repeated unaries are
part of the learning process. We expect longer training, and gradual introduction of the
grammar ( negation and ask are not important until we have a basic understanding). Please
store the order in which operations are learned with the Assessment tool. Tests are allowed
to bypass that order if they wish to test specified operators as a unit test instead of
child development." So no bar is added to the model. A test of a model with no grammar
learned names the operators that run (`rulesAvailable`). The sets that exist, in
`test/test_item18_expect.py`: `READING` (every operator but `done` and the unaries),
`CANONICAL_READING` (`READING` less `bind` and `swap`), `LADDER_READING` (for
`data/ladder.grammar`); and `CONTROLLED_READING` in `test/test_ltm_consolidation.py`. The
stored order of learning is the `opens` of `data/lessons/age-chart.json`, read by
`Assessment.operator_order`.

Other effects a test may meet: a second positional index is now one value a row (`[B]`), not
one number; the stage (`stage_cs_lang`) is called at every round with a gate, and no host
read decides whether to call it; `Language.operator_ceiling` is `max(attentionBudget,
occurrenceCapacity) + 1 + generateBudget`; `SentenceStrata` is sized by the loop's rounds
(`operators=`); score patches on `chooser.score_binary` / `score_unary` no longer pick the
rule (the menu does); a taken rule (`only_rule`) has no variants, so a fixture that expects
two compose departures may find none.

## 2. Running tests

- One or a few files, from the repository root:
  `BASICMODEL_DEVICE=cpu PYTHONPATH=bin .venv/bin/python -m pytest -p no:cacheprovider -q
  <files> </dev/null`. Always redirect stdin from `/dev/null`. Add `-n 5 --dist loadfile`
  for several files.
- The taught cut (`test/taught_cut.py`) takes about 17 minutes to teach, once for each test
  process that uses it. To iterate, save `taught_cut._TAUGHT` with `torch.save` after one
  teaching and load it in a small pytest plugin (`-p <plugin>`) that sets
  `taught_cut._TAUGHT` at import. Never commit the plugin or the saved cut, and teach the
  cut afresh on the commit you test before trusting a result.
- The whole suite does not finish on the development laptop. Run it on ArborStudio: export
  the commit to its own folder (`git archive <commit> | ssh arogers@ArborStudio.local 'mkdir
  -p ~/WikiOracle/item14-runs/<name> && tar -x -C ~/WikiOracle/item14-runs/<name>'`), link
  `.venv` to `~/WikiOracle/basicmodel/.venv`, and run `nohup .venv/bin/python -m pytest -p
  no:cacheprovider -q -n 9 --dist loadfile --junitxml=branch.xml test > branch_sweep.log
  2>&1 < /dev/null &`. It takes two to three hours since the merge: babbling rows spend
  every turn, so tests on untaught models are slower than they were, and the last one
  percent of the run takes close to an hour.
- Compare two junit files by test id; a test counts as broken by the branch only where it
  fails on the branch and passes on the baseline.
- After any change to the loop or the STM tree, run at least the set listed under "Picking
  this up" in `doc/plans/handoff/2026-12-04-item1-4-handoff.md`.

Whole-suite results on ArborStudio (folders under `~/WikiOracle/item14-runs/`):

| Run | Failed | Errors | Passed |
|---|---|---|---|
| `main` baseline, `base-c2da3aab78` | 96 | 54 | 7534 |
| `branch-dfac023728` | 129 | 52 | 7511 |
| `branch-83c0b850c2` | 125 | 55 | 7493 |
| `branch-4aae5c446a` (with the fixes of section 3.1) | 110 | 55 | 7508 |

The 54 errors of the baseline are almost all one setup failure (46 with
`subprocess.CalledProcessError: Command '['git', …`, the export has no `.git`) and one
collection failure; they are not the branch's.

## 3. The failures to fix

The newest whole-suite run is at `4aae5c446a`: **25 tests fail there that do not fail on
the `main` baseline** (41 at `83c0b850c2`, before the fixes of section 3.1). They are
listed in 3.0, which is the list to work from. Sections 3.1 to 3.3 were written from the
earlier run and from the fixing agents' reports; a test named there and absent from 3.0
passed in the newest run, which for an intermittent test proves little.

One commit after `4aae5c446a` changes code and has not had a whole-suite run:
`eab9cfa80b` (the answer's weight in a path's cost; `bin/WholePaths.py` and two test
files). Its own files' tests were run. Run the suite at the head first and work from that
list if it differs.

### 3.0 Failing at `4aae5c446a` and passing on the `main` baseline (25)

| Test | Message |
|---|---|
| `test_definition_integrity::test_new_definitions_do_not_alias_later_sentence_identities` | `ValueError: TruthSet input did not produce a selected grammatical closing` |
| `test_form_subspaces::test_native_lesson_certificate` | `AssertionError: Tensor-likes are not close!` |
| `test_grammar_object_leaves::test_grammar_deposits_each_word_with_its_own_code[aligned]` | `AssertionError: every real word must be deposited once; observed 4 word leaves` |
| `test_interleave_lifecycle::test_failed_open_read_leaves_the_input_and_teacher_address` | `assert tensor(1) == 3` |
| `test_interleave_lifecycle::test_input_encoder_bytes_and_sentence_boundaries` | `assert 2 == 4` |
| `test_interpret_bias::test_fresh_reader_interprets_each_word_once` | `assert (1 == 1 and 32 < 32)` |
| `test_item12_optimization::test_step4_cross_brick_memory_carries_across_successive_bricks` | `AssertionError: assert 1 == 2` |
| `test_item135_look_history::test_compose_round_history_records_the_grammar_choice_through_done` | `torch._dynamo.exc.UncapturedHigherOrderOpError: This higher order operator doesn't work un` |
| `test_item14_unmuxed_read::test_2_a_words_symbol_returns_its_rows_and_no_others` | `AssertionError: no row of a form found only in another word` |
| `test_item16_things::test_e7_put_back_with_a_sentence` | `assert False` |
| `test_item17_echo::test_echo_a_word_and_its_mark_with_its_own_looks` | `Spaces.ConceptRowCapacityError: concept order 2 capacity exhausted` |
| `test_item17_echo::test_the_state_is_enough_for_two_words` | `AssertionError: short of two words (value, needed): {'leaves under the idea': (1, 2), "ans` |
| `test_item17_in_order::test_a_supplied_reading_in_order_scores_in_order_and_the_exchanged_one_does_not` | `assert ([False] == [True]` |
| `test_item17_looks::test_38a_every_word_is_read_once` | `AssertionError: ('alpha gamma', [1, 2])` |
| `test_item18_perceptual_scalar::test_intervals_generalize_their_percepts_and_have_distinct_codes` | `AssertionError: assert set() == {'alpha', 'beta'}` |
| `test_item18_reduction::test_43_kept_sentence_field_retains_its_occurrence_reference` | `AssertionError: assert (SentenceEndState(meaning=ConceptualMeaning(polarity=True, role_ref` |
| `test_item20_round5_repair::test_default_pinned_banks_use_the_declared_word_bound` | `assert (256 + 32) == ((256 + (3 * 256)) + (2 * 8))` |
| `test_loop_of_looks::test_10_interpret_departure_keeps_the_focus_that_reached_its_word` | `assert 1 >= 2` |
| `test_ltm_consolidation.TestProvisioning::test_provisioned_rows_are_real_encodings` | `ValueError: TruthSet input did not produce a selected grammatical closing` |
| `test_native_attention_field::test_native_reads_one_supported_word_and_charges_only_kept_trial` | `assert [[True, False...False, False]] == [[True, False... False, True]]` |
| `test_one_attention::test_native_attention_keeps_every_complete_letter_run` | `AssertionError: {'forms': <WordConceptPool.WordLabels object at 0x12c331d90>, 'accepted':` |
| `test_reading_curriculum::test_curriculum_gate_counts_one_word_only_for_active_rows` | `AssertionError: assert ['red', 'blue'] == ['red', 'blue green']` |
| `test_reading_curriculum::test_order_lesson_gate_reports_list_inverse_separately` | `assert [[0], [0]] == [[0, 2], [0, 2]]` |
| `test_sentence_fullgraph_regions::test_whole_sentence_forward_fullgraph_no_breaks` | `torch._dynamo.exc.UncapturedHigherOrderOpError: This higher order operator doesn't work un` |
| `test_whole_path_repairs::test_two_explore_paths_credit_their_own_compose_and_attention_state` | `AssertionError: the fixture must expose two legal compose departures` |

### 3.1 Fixed after that run (confirm, do not redo)

| Test | What was wrong | Fix |
|---|---|---|
| `test_grammar_separator::test_mixing_delimiter_is_perceived_not_pushed_and_said_again` (4 parameters) | the hook did `int(index)` on a `[B]` index and counted rule rounds and closed-gate calls as pushes | `384faa8f4d` (the test's hook; its comment "not even with a closed gate" was read as not applying to a round at which nothing arrived: a judgment, say so if you disagree) |
| `test_occurrence_coordinates::test_input_symbols_keep_their_word_starts_even_when_the_word_repeats` | babbling (`non`, `bind`) | `384faa8f4d`, `LADDER_READING` |
| `test_native_attention_field::test_trial_leaf_mask_does_not_leak_to_the_next_trial_or_commit` | the stub did not pass the loop round's departures; babbling | `7cf6ceba27` |
| `test_item17_one_rule_measure::test_one_rule_taught_to_be_undone[surface]` | a test wrapper did not pass a `legality=True` reading through | `7cf6ceba27` |
| `test_identification_evidence::test_native_sentence_carries_paired_identification_to_its_row` | babbling (`non`) | `597ba8bd1d`; still fails about 1 run in 6, see 3.3 |
| `test_no_graph_at_sentence_end::test_xor_batches_hold_no_graph` | the expectation stages kept after the loop held the loop's graph | `c5e4b175a6` (`bin/SentenceAttends.py`, `.detach()`) |
| `test_parts_of_speech::test_kept_readings_alone_supply_argument_views`, `test_percept_transitivity::test_native_kept_readings_have_transitive_percept_codes` | babbling (`bind`, a marker, `swap`) | `6986760c54`, `4aae5c446a` |
| `test_ltm_consolidation` `TestProvisioning` (2) and `TestRuntimeUserIngestion` (4): "a supplied truth cannot assert an open reference" | the fixture's score patches no longer pick the rule; the untaught model took `bind` over its one word about 30 times, which opens a reference | `dbcced6b65`, `CONTROLLED_READING`; a residual miss remains, see 3.3 |
| `test_item20_round5_unary::test_sentence_storage_uses_the_existing_execution_bound_without_resize` | asserted the old bound | fixed in `83c0b850c2` |

### 3.2 Still failing, by what is known

Babbling by an untaught model, by the look of the message, not traced; the likely fix is
the test naming its operators:

| Test | Message |
|---|---|
| `test_item17_echo::test_echo_a_word_and_its_mark_with_its_own_looks` | `Spaces.ConceptRowCapacityError: concept order 2 capacity exhausted` |
| `test_item17_root_trace::test_the_word_from_its_look_to_the_walks_leaf` | the same error (it also timed out when run alone on the laptop) |
| `test_item17_echo::test_the_state_is_enough_for_two_words` | `short of two words (value, needed): {'leaves under the idea': (1, 2), …}` |
| `test_item17_word_said_back::test_production_operands_are_available_before_the_answer_is_scored` | `AssertionError: [{'Felix'}, {'Felix'}, …]` |
| `test_loop_of_looks::test_10_interpret_departure_keeps_the_focus_that_reached_its_word` | `assert 1 >= 2` (a later version of the test uses `READING`; confirm at the head) |
| `test_item17_looks::test_38a_every_word_is_read_once` | `AssertionError: ('alpha gamma', [1, 2])` |
| `test_interpret_bias::test_fresh_reader_interprets_each_word_once` | `assert [2, 4] == [0, 2, 4]` |
| `test_reading_curriculum::test_curriculum_gate_counts_one_word_only_for_active_rows` | `assert ['red', 'blue'] == ['red', 'blue green']` |
| `test_native_attention_field::test_native_reads_one_supported_word_and_charges_only_kept_trial` | `assert 3 == 2` |

A count or a layout that the branch changed on purpose; decide whether the test's number or
the code is right, and say which you changed:

| Test | Message |
|---|---|
| `test_item20_round5_repair::test_default_pinned_banks_use_the_declared_word_bound` | `assert (256 + 32) == ((256 + (3 * 256)) + (2 * 8))`: the right side is the old bound of three rounds a word and two a slot at the close |
| `test_grammar_object_leaves::test_grammar_deposits_each_word_with_its_own_code[aligned]` | `every real word must be deposited once; observed 4 word leaves` |
| `test_interleave_lifecycle::test_failed_open_read_leaves_the_input_and_teacher_address`, `::test_input_encoder_bytes_and_sentence_boundaries` | `assert tensor(1) == 3`, `assert 2 == 4` |
| `test_item12_optimization::test_step4_cross_brick_memory_carries_across_successive_bricks` | `assert 1 == 2` |
| `test_item14_unmuxed_read::test_2_a_words_symbol_returns_its_rows_and_no_others` | `no row of a form found only in another word` |
| `test_item17_in_order::test_a_supplied_reading_in_order_scores_in_order_and_the_exchanged_one_does_not` | `assert ([False] == [True]` |
| `test_math_chain::test_the_ordinary_vp_composes_by_supplied_looks_that_are_charged` | `assert False` (absent on the baseline: a new test) |
| `test_percept_collection_binding::test_bind_percept_collection_reads_membership_not_coordinate_overlap[2.0-True]` | `KeyError: 'reference'` |
| `test_selected_relation_meaning::test_forward_anchor_capture_survives_text_and_grammar_changes` | `AttributeError: 'NoneType' object has no attribute 'lexical_forms'` (it varied between runs before the branch too) |

Traced and not fixed:

| Test | What is known |
|---|---|
| `test_form_subspaces::test_native_lesson_certificate` (`Tensor-likes are not close!`) | Intermittent with the default operators (fails when a row repeats `bind`, `swap` or `non`). With `CANONICAL_READING` it failed 4 of 4: once a binary rule such as `part` or `surface` applies to "cat cats", the word's codebook row no longer equals its form. This may be a defect in the model and not in the test. |
| `test_item135_look_history::test_compose_round_history_records_the_grammar_choice_through_done` (`UncapturedHigherOrderOpError`) | A compiled capture of the loop. It failed before the column change too. Same family as `fullgraph no_breaks` in section 5; trace it only as far as saying whether it is the same cause. |
| `test_item16_things::test_e7_put_back_with_a_sentence` | Fails with an old saved cut, also on `main` alone with that cut; passed once with a cut taught on the head. Not traced. |
| `test_item18_trust::test_51[False]` | Not in the list above because it runs 16 minutes; it fails since `83c0b850c2`. It patches `score_binary` to force `conjunction`, which the loop no longer obeys. It needs its own named operators. |

### 3.3 Intermittent

| Test | Rate seen | What is known |
|---|---|---|
| `test_ltm_consolidation` provisioning tests ("TruthSet input did not produce a selected grammatical closing") | about 1 run in 12 | Each truth is one unit. Where the untaught look scores the word's concept at or below zero the word is never found, every later look is the same, and the row spends all 32 turns attending. The same rate on the commit before the fix; not seen in 28 runs on `main`, which is too few to clear `main`. A fix by supplied looks for a supplied truth is Alec's call (section 5). |
| `test_identification_evidence::test_native_sentence_carries_paired_identification_to_its_row` | about 1 in 6 | A closing thought replaces the field's evidence with (0.8, 0.6) or (0, 1) where the stored row has (0.8, 0). On `main` (0.8, 0) in 6 of 6 runs. Not traced. |
| `test_item20_round7_episodes::test_content_query_retains_entries_in_requesting_stm_and_preserves_perception` | about 2 in 5 | A one-word row attends every round, or takes `done` every round, and its clause is never written (`KeyError`). Naming its operators did not help. |

### 3.4 The overflow in training

`OverflowError: all constructed sentence trials are still retained`
(`SentenceStrata.capture`, `bin/SentenceStrata.py`). No test of the suite fails with it in
any whole-suite run, `main` included. It was seen only in a measurement probe: the small
canonical fixture, every operator running including `done`, the echo of one sentence
trained for 5 to 10 passes, in two of four models. A second probe did not reproduce it in 7
models (six of them 15 passes).

What is established: in sentences where a path took `done` early, a trial store was
captured and never released. In `_clause_end_state` (`bin/Models.py`, near
`strata.release_trials(b)`), a row with no clause and no location reaches `continue` before
the release. In the second probe those stores were dead by the next capture, so nothing
overflowed.

A hypothesis, not shown: the first probe kept every finished `Path` in a list between
measurements, each `Path` holds its readings' trees, and one unreleased tree so held is
enough to fill the stores. If so the probe was the holder and the skipped release is the
defect. To settle it: keep every path as the first probe did, print `gc.get_referrers` of
the retained programs at the crash, and if confirmed release every row's trials at the
close (move the release before that `continue`). The same probe once stopped with
`RuntimeError: identity map requires finite coordinates in [0, 1]` (`bin/Layers.py:192`,
from `Language._stacked_reduced`) at pass 9; not traced.

### 3.5 Failing on `main` as well (not the branch's)

`test_whole_paths::test_omission_target_one_matches_removing_omission_from_the_native_path`
(`member_cut` buffers never match between two runs); `test_item20_round1` (3 tests);
`test_item55_mechanisms::test_surface_inverses`; `test_mental_age::test_counting_above…`;
`test_item18_expect::test_81…` and
`test_item17_word_said_back::test_the_answer_depends_on_the_spoken_request` (both accepted
in `test/failures_ok.txt`); `test_output_walk::test_answer_materialises…` (varies);
`test_item18_fields::test_grammar_declares_three_independent_kinds` (reads global grammar state another test
left); an intervals test of `test_item18_perceptual_scalar`; `test_item14_meta_concept::test_b`. The
baseline's junit file has the full list of 96.

## 4. The rules that bind a fix

1. No switch between the old grammar and the new: no flag, parameter or default that brings
   back rounds inside a word's arrival or composition outside the loop.
2. No host read inside the loop: no Python branch on a tensor's value in
   `_run_compose_loop` or what it calls each round. A round no row takes is a masked no-op.
3. Defaults live in `data/model.xml` and `data/model.xsd`.
4. A hand-set constant is a power of two; prefer deriving a bound from the budgets.
5. No skipped test, no xfail, no fixed seed, no loosened tolerance.
6. No legacy path kept for a removed design: remove its code, parameters and the tests that
   exist only for it. The suite has more tests than wanted; change or reuse a test before
   adding one, and add none for a case that shows nothing.
7. A test of a model with no grammar learned names its operators (`rulesAvailable`), with a
   comment that says which operator it was seen to repeat. Do not add a bar to the model to
   stop a repeated operator.
8. Never change what a test asserts to make it pass without saying so in the commit message
   and in your report, with the reason the old assertion no longer describes the design.
9. A fix that needs a design decision is not yours to make: stop and write the choices.
10. Check every quotation and reference against its source before it goes into a document.

## 5. Not yours to do

Plans awaiting Alec's review; build nothing from them:
- `doc/plans/2026-12-05-item1-4-push-and-interpret.md` (`push()`, `interpret()` as
  operators; section 4a: `output` as a pop, `drop()`, no cost on `output`, all open).
- `doc/plans/2026-12-05-item1-4-loop-for-non-sentence-input.md` (step 7 puts `output` on the
  menu; his ruling on a forced output's extra cost is under revision).
- `doc/plans/2026-12-05-item1-4-look-on-non-text.md`.

Needing his call; leave the tests failing and do not work around them:
- `test_sentence_fullgraph_regions::test_whole_sentence_forward_fullgraph_no_breaks`: a
  word's arrival now runs inside the compiled `torch.while_loop` body and sets a module
  attribute there (`present_word` → `setW`), so the graph cannot be captured without making
  the arrival's perception free of side effects.
- `test_whole_path_repairs::test_two_explore_paths_credit_their_own_compose_and_attention_state`:
  it asserts two compose-choice departures and that each path's `_compose_forced_slots`
  differ; under the one menu a taken rule has only its own variants and this fixture has
  none.
- Supplied looks for a supplied truth (the miss of section 3.3).
- `bind` and `swap` left out of `CANONICAL_READING` and `LADDER_READING`: they are not
  declared unaries; leaving them out was a fixing agent's choice.
- The ages given to operators in `data/lessons/age-chart.json` (`opens`) are a draft.
- `lift` and `lower_unary` undo one another and are not declared inverses.

## 5a. Changed after this file was written (2026-12-05)

A legacy cleanup followed: in `bin/SentenceAttends.py`, `_read_round`, `_step_round` and
`_choose_round` take every argument (no round outside the loop's schedule),
`_look_interpret_and_spread` takes no `anticipated`, and the walk state has no `regions`,
`narrow_fn` or `look_interpret_fn`; in `bin/Models.py` three unused `_protect` blocks are
gone. A test or stub that calls those with the old arguments needs the new ones. Alec's
later answers on `push()` are in the long record under "Alec's answers to five questions"
and "Whether attending registers in STM"; they change nothing that is yours.

One more failure for your list, seen after this file was written:
`test_item17_looks::test_30_33a_35_36_42_the_bank_the_where_wires_garbage_the_same_look_and_an_unknown_word`
(`assert [0] == [0, 2]`: a supplied reading does not take the word not yet known). It
fails at `18c60b6796` and after the cleanup alike, one run each, and passed in the
whole-suite run at `4aae5c446a`. Not traced.

## 6. Where to commit

Work on a branch of your own cut from `main` after the merge (or from
`item1-4-single-stage` at its head if the merge has not landed), one commit a fix or a
group with one cause, each message saying which tests it fixes and how they were run. Do
not push to `main` and do not merge; Alec does both. Report, for each test of section 3.2
and 3.3: fixed (commit, what was wrong), not fixed (what you found), or needs a decision
(the choices). State plainly what you ran and what you did not.
