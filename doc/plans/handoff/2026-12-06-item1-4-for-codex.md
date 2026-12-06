# Item 1.4: failing tests and two renames (for Codex, 2026-12-06)

This file stands alone. It tells an agent that has seen none of today's work what changed on
`main`, how to run tests, which tests fail, what the two renames are, what binds a change,
and what is not yours to do. The earlier file of the same kind,
`doc/plans/handoff/2026-12-05-item1-4-for-codex.md`, still holds for its sections 1 (the one
loop) and its rules; read it first if you have not.

Work on `main`. Claude is working on `main` too; section 6 says which files are whose.

## 1. What changed on `main` since the last hand-off

| Commit | What |
|---|---|
| `e1d3a135f2` (step 1) | a path pays one `operatorCost` for each round taken |
| `34cc7be4af` (step 2) | `push` is an action of the round, the last of a choice; the loop forces none, so a word `attend` took reaches STM only where a round takes `push` |
| `e1c5a7ecf9` | merge of `origin/item1-2` (resolution in `todo.md`) |
| `a06bba92a9` | item 1.3's merge (`doc/RunLoop.md`) |
| `d322d39848` | merge of `origin/item1-4` (`select` in `doc/RunLoop.md`) |
| after it | `architecture.minimalWFF`: `operatorCost` is charged only with it on (default off) |

**The consequence that explains most new failures.** After step 2 an untaught chooser may
attend to the same word round after round and never push it. Nothing in the model's loop
forces a push ("the model's loop forces NO push": Alec; `push` is learned). A test of what
the model does with its words on the tree must supply the pushes itself. The fixtures are in
`test/reading_fixtures.py`:

- `push_where_offered(model, monkeypatch)`: supplies the `push` of each unit at the round
  after it was attended to; every other round's choice is the chooser's.
- `take_no_rule(model, monkeypatch)`: `attend` while a word is left, each `push`, then
  `done`; no compose rule.
- `take_offered_rules(model, monkeypatch)`: each `push`, then the first offered rule, then
  the next `attend`; then `done`.
- `read_in_source_order(model, monkeypatch)` and `SourceOrder()`: the reading in the
  text's order.

A fixture may supply pushes. Code in `bin/` may not force one.

**The second consequence.** With `minimalWFF` off, `model.languageSpace.operator_cost` is
`0.`. A test that states a path's operator cost must turn the flag on (see
`test_item14_not_trying.py::test_d…`, which passes `architecture={'minimalWFF': True}`), or
it asserts nothing.

## 2. How to run

- One file: `BASICMODEL_DEVICE=cpu PYTHONPATH=bin .venv/bin/python -m pytest -p
  no:cacheprovider -q --tb=short test/<file>.py`
- Several: add `-n 6 --dist loadfile`.
- Many of these tests build the taught cut first (`test/taught_cut.py`, `taught_cut()`),
  which takes minutes a process and is cached for the process. Run a file's tests together.
- The whole 48-file set of "Picking this up" in
  `doc/plans/handoff/2026-12-04-item1-4-handoff.md` takes about 70 minutes on eight cores.

## 3. The failing tests

From the 48-file set on `main` at `e268044d10` (after step 2 and the 1.2 merge):
17 failed, 1 error, 552 passed, 12 skipped, 2 xfailed.

### 3.1 Not dated: failing after step 2 or the 1.2 merge, cause not yet found

I do not know which change broke each of these. `git bisect` between `0fdd102b7c` (before
step 1) and `e268044d10` will say; a rerun at those two commits was started and had not
finished when this was written.

| Test | First error | What I can say from reading |
|---|---|---|
| `test_item17_looks.py::test_38a_every_word_is_read_once` | `('alpha gamma', [1, 2, 2, 2, 2, 2, ...])`, expected `[0, 1, 2]` | Its docstring says each push is supplied; the test calls no push fixture. Probably needs `push_where_offered`. |
| `test_item17_looks.py::test_41_a_sentence_whose_trees_do_not_reduce_is_written_as_silence` | `assert 1 == 2` on `len(range(0, 1))` | Two words expected in STM, one found: no push supplied. |
| `test_item14_attend_reads_the_stack.py::test_a_the_request_at_the_next_look_reads_the_stack_the_last_look_left` | `('alpha gamma', 6, 3)`: 6 reads against 3 recorded looks | Already uses `take_no_rule`. The test counts one read a look; a `push` round now also reads. Read the test before changing it. |
| `test_native_attention_field.py::test_native_reads_one_supported_word_and_charges_only_kept_trial` | 3 trial reads where 2 are expected | Already uses `read_in_source_order`. |
| `test_item18_expect.py::test_81_expectation_restores_the_omitted_native_word` | a sum expected `0` is `0.6059` | Already uses `SourceOrder` and `push_where_offered`. |
| `test_item17_reading_memory.py::test_closed_operand_keeps_its_explicit_identity_and_gradient_through_stm` | `{'bindings': ()}` against `(('_identity', ('sym', 7)),)` | |
| `test_item17_reading_memory.py::test_the_stm_head_names_the_operators_and_their_operands` | `'surface' in []` | No operator was taken: probably no push supplied. |
| `test_item17_reading_memory.py::test_retained_occurrence_references_survive_stm_expiry_and_restore` | `('ltm', 'name-v1', 3) == ('ltm', 'name-v1', 1)` | |
| `test_sentence_compose.py::test_real_sentence_bricks_train_and_carry_context[False]` | `all(...)` false over `(0, 'exploit')` entries | |
| `test_sentence_compose.py::test_disabled_sentence_prediction_leaves_adam_momentum_unused` | `KeyError: 'arrival_count'` | `arrival_count` is set in `bin/Models.py` near lines 20637 and 20689 and read at 20879 and in `bin/WholePaths.py:205`. One path builds an observation without it. This may be the 1.2 merge. |

### 3.2 Failing before step 1 (older; yours if you can find the cause)

| Test | First error | Notes |
|---|---|---|
| `test_item18_trust.py::test_52_…`, `test_51_…[False]`, `test_51_…[True]` (error) | `OverflowError: LTM0 construction capacity exhausted; forgetting is required` and `(0.0, 0.026…) == approx((0.766…, …))` | The overflow is traced in the 2026-12-05 hand-off. |
| `test_whole_path_repairs.py::test_two_explore_paths_credit_their_own_compose_and_attention_state` | `the fixture must expose two legal compose departures`, `0 >= 2` | |
| `test_whole_paths.py::test_omission_target_one_matches_removing_omission_from_the_native_path` | `AssertionError: wholeSpace.member_cut.codes` | |
| `test_item14_meta_concept.py::test_b_alternation_makes_the_word_and_the_intensity_read_each_other` | `'' == 'two'` | |
| `test_item55_mechanisms.py::test_surface_inverses` | `KeyError: 'lesson_slot'` in `_native_step_comparison` | The test's own code reads a key the model no longer makes. |
| `test_signal_router_scorer.py::test_scores_and_probabilities_match_explicit_enumeration` | `Tensor-likes are not close!` | Not in the 48-file set. Fails with `minimalWFF` on or off; I have not checked whether it predates step 1. |

### 3.3 Not yours

- `test_operators_final_b.py::test_forced_not_and_or_descend_and_snapshot_certificate`: a
  residual of about `1.5e-3` against `1e-12`. The nominated word's leaf has zeros in the
  context band where the primed bank code has small values. It waits on Alec's decision;
  do not loosen the tolerance.
- `test_item14_not_trying.py::test_e_the_gradient_reaches_the_compose_chooser_and_lowers_done`:
  flaky (two probabilities equal to four places); leave it.

## 4. Rename one: "look" becomes "attend"

Alec, 2026-12-06: "please don't call it the looks buffer any more, and try to say attend
instead of look in general, since attend also covers non-visual modalities."

`attend` is the operator's name already. What is renamed is the word "look" for one taking
of it, and "the looks' buffer" for what it holds, which is **the attended field**.

- About 800 identifiers in `bin/*.py` contain `look` (not counting `lookup`, which is a
  different word and stays). The common ones: `look`, `looks`, `looked`, `Looks`,
  `SentenceLooks`, `look_trials`, `_look_inputs`, `LookForecast`, `look_credit`,
  `look_costs`, `LookBuffer`, `choose_look`, `STMLookHistory`.
- Files named for it: `bin/SentenceLooks.py`, `bin/LookForecast.py`, and tests
  (`test_item17_looks.py`, `test_loop_of_looks.py`, `test_open_look.py`,
  `test_look_forecast.py`, `test_item135_look_history.py`). The prototype and report scripts
  under `test/` (`looks_prototype*.py`, `looks_round2*.py`, `looks_where_trial.py`,
  `look_path_probe.py`) are records of past measurements; ask before renaming them.
- Config keys and term names that contain it (grep `data/model.xml`, `data/model.xsd`,
  `doc/Params.md`; the registry's terms; the meters' `counts['look']`). A renamed config key
  is renamed in the XML, the XSD and `doc/Params.md` in the same commit.
- Names to propose, for Alec to confirm before the commit: a "look" is an **attention**
  (noun) or the row **attends** (verb); `Looks` → `Attending`; `LookBuffer` →
  `AttendedField`; `choose_look` → `choose_round` (it chooses a round's operator, of which
  `attend` is one). Put the full map of old to new names at the top of the commit message.
- One commit, names only: no behaviour, no reformatting, no reordering. The 48-file set
  must give the same passes and failures before and after it.
- No aliases and no old names kept: this code base keeps no legacy names.

## 5. Rename two: `output` becomes `act`

Alec, 2026-12-06: "Important renames: output → act()". `doc/RunLoop.md` has the operator
list: `attend`, `push`, `pop`, `act`, `close`, `query`, `cognize`, `synthesize`, `analyze`,
`select`, `process`, and under System2 `think`, `infer`, `parts`, `wholes`, `implies`,
`interpret`, `name`, `next`, `bind`, `ask`, `define`.

- Rename the **operator** `output` to `act`: the grammar rule's name (`bin/Language.py`
  near line 1270 names `('name', 'output')`), its menu entry and need, its tests, and the
  docs that name the operator.
- Do **not** rename the loss objective `"output"` (`bin/GradientDiagnostics.py`,
  `bin/Layers.py`, `bin/Models.py`), the normalizer's `which="output"`, `outputSpace`,
  `bin/Output.py`, or "output" as the ordinary word for what a model emits.
- Names only. `act` is to become a pop of the right branch of the STM tree that removes
  what it reads, and `drop` is to remove the root; Claude builds that on top of your
  rename. Do not change what the operator does.
- Other renames `doc/RunLoop.md` implies (`done` and `close`, `think`): list what you find
  in your report and change none of them; Alec has not ruled on each.

## 6. What binds a change

- No skipped or xfail tests added, no fixed seeds, no loosened tolerances.
- A removed design leaves no legacy code, parameters or tests.
- The model's loop forces no `push`. Only a test fixture may supply one.
- A citation in a doc is checked against its source before it goes in.
- Commit messages end with your own attribution line.
- No force-push and no history rewrite on `main`.
- **Files.** Until Claude says its `interpret` work has landed, do not change behaviour in
  `bin/SentenceLooks.py`, `bin/Memory.py`, `bin/Language.py` or `bin/TreeEvaluation.py`.
  A fix that needs one of them: say so in your report and stop on that test. Do the test
  fixes of section 3 first. Do rename one only after Claude's `interpret` commit is on
  `main` (ask), since it rewrites those files.

## 7. What is not yours

- `interpret` left uncompiled until `done`; `act` as a pop; `drop`; the forced close.
- STM without `STMChunks` (the tree held as relations and ideas): item 1.2's.
- The operators of `doc/RunLoop.md` that are not built (`select`, `process`, `think`, …):
  item 1.3's.

## 8. What to report

For each test of section 3: fixed (commit, cause in one line), or not fixed (what you
found). For each rename: the map of names, and the 48-file set's counts before and after.
