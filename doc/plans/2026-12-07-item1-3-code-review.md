# Code review of item 1.3's landing of 2026-12-07

Reviewed: `23a195b7d3..347cb35aee`, seven commits of `item1-3`, merged into `main` on
2026-12-07 (`cf5fd8e6b8`). Read by a fresh reviewer and checked by Claude. Everything was
run on CPU, eager; no compiled or `torch.while_loop` run and nothing on MPS. "Confirmed"
means read in the code or run; "plausible" means argued from the code and not run.

For item 1.3 to take up when it next pulls `main`. The defects are also listed under
"Open issues" in `todo.md`.

## What was run

Fifteen test files on the merged tree, and the failing ones again on `item1-3`'s own tip.

| Test | Merged `main` | `item1-3` tip |
|---|---|---|
| `test_item13_pending_utterance.py` (3 tests) | fail | pass |
| `test_item135_delimiters.py::test_positional_checkpoints_restore_the_flags_of_the_named_operators` | fail | fail |
| `test_item18_operators_a.py::test_73_lowered_word_keeps_its_selected_concept_through_an_event_close` | fail (`StopIteration`) | fail |
| `test_thought_operation_catalog.py::test_complete_grammar_exposes_its_declared_canonical_thought_operations` | fail | fail (and one more) |
| `test_item18_marker.py::test_86_compose_and_generate_choose_each_kernel` | fail (`'Sigma4' object has no attribute 'weight'`) | fail |
| `test_sentence_identity.py` (2 tests) | fail (`StopIteration`) | fail |
| `test_item18_extend.py::test_39_recalled_generation_obeys_the_shared_allowance_before_walking[6]` | fail (`QueryWorkExhausted`) | fail |

Passing in full on the merged tree: `test_item13_stm_prediction`, `test_item13_extend_prototype`,
`test_operator_catalogue`, `test_query_executors`, `test_generation_catalog`,
`test_item14_single_output`, `test_item17_tree_attend_trial`.

**The merge's own failure.** The three tests of `test_item13_pending_utterance.py` fail only
after the merge. With item 1.2's learned legality off (`languageSpace.learned_legality` false,
by a test-only plugin) all three pass. The demonstration in that file opens the operator at
the first round whose `rules` offers the `pending` column; with learned legality on, the
offer no longer says which rules are legal at a round. Neither branch is wrong alone. It is
not hidden by turning the default off in the test: the review of item 1.2 names that as a
defect where it was done.

## Findings, most serious first

1. **Retiring the eight rules leaves the tests of them behind, failing.** Confirmed by
   running thirteen test files at the merge-base and at the tip: 3 failures before, 38 after.
   Three signatures: `StopIteration` where a fixture looks up `change`, `verb` or `modifier`
   in the catalogue (`test/chunk_fixtures.py`, `test/test_clause_acceptance.py`);
   `KeyError: 'change'` (`test/test_clause_grammar.py`); `ValueError: thought operation
   'isPart'/'isTrue' is not registered by this grammar` (`bin/Queries.py`). Files with new
   failures: `test_clause_acceptance` (8), `test_predicate_identity` (6),
   `test_grammatical_query_vps` (5), `test_reference_participants` (4), `test_operators_final`
   (3), `test_sentence_identity` (2), `test_part_closing` (2), and one each in
   `test_grammar_sections`, `test_thought_operation_catalog`, `test_query_registry`,
   `test_clause_grammar`, `test_query_vp_boundaries`, `test_item18_operators_a`. 127 test files
   name one of the retired rules; thirteen were run, so the count is a floor.

2. **The grammar's inventory is pinned by no test.** Confirmed.
   `test_item18_operators_a.py` lost the three sets of rule names it asserted for compose,
   generate and thought (the test was failing and its assertions were removed). What replaced
   it in `test_operator_catalogue.py` compares `doc/ModelLoop.md` with the grammar, so a rule
   removed from both passes; and it checks that a row's linked test exists, not that the test
   exercises the operator the row names.

3. **Host reads and Python loops in the round's path.** Confirmed by reading; `focus_process`
   was tensor code before. `bin/SymbolField.py`: a loop over `nested.nonzero().flatten().tolist()`
   that runs whenever the grammar has both `pending` and `compound`, as `complete.grammar`
   has; `reduced_operand`, called every round from `anticipate`, with `bool(selected.any())`,
   `.tolist()`, a tree walk a row and `int(address)`. For a mereological operand the walk
   reaches `Extension.project_reference`, which loops over the whole concept inventory, and
   `boundary_witnesses`, which decodes one place at a time. `focus_process` runs twice a
   round. Plausible, not run: under `torch.compile` or `torch.while_loop` the unguarded loops
   are data-dependent control flow and will break the graph or fail to trace.

4. **What the retired rules left in the code.** Confirmed. `bin/TreeRead.py`,
   `prediction_operands`: a branch for `change`, its variable named `legacy`.
   `bin/Extension.py`: `NARROW` lists `modifier` and `verb`; `CONTENT` lists `preposition`,
   `change`, `isPart`, `isEqual`, and its `part` and `whole` are dead since the
   mereological check comes first. `data/complete.grammar`: twelve `<!-- Retired: ... -->`
   comments, and a comment that still describes `verb` and `modifier` as live.
   `doc/ModelLoop.md` ends "Grammars that explicitly declare these operators can still use
   their implementations", and other grammars do declare them. The messages of
   `bin/Language.py` and `bin/Queries.py` that tell a user to use `isTrue`, `isPart` or
   `isEqual` now name retired rules. **For Alec:** if the eight are retired from one grammar
   only, the no-legacy rule does not apply and finding 1 is what is owed; if they are
   removed, all of this goes.

5. **An alias kept for a renamed function.** Confirmed: `stimulate = wholes`
   (`bin/FieldProjection.py`), used by `bin/ReferenceClose.py`, about seven test files and
   `doc/Architecture.md`.

6. **`part` and `whole` now raise where they returned the content.** Plausible.
   `Extension.restrict` raises `ValueError('... requires the conceptual hierarchy')` with no
   owner in the context, for every caller of `compose_extend` and `generate_extend`;
   `reduced_operand` passes an owner that is `None` where the LTM store has none, so a bound
   `part` subtree would end the round with an error.

7. **Binary `union` and `intersection` enter the STM's binary catalogue of every grammar.**
   Plausible. `bin/Language.py`: `binary_field` is true of any two-place field-only layer,
   not of the four new witness layers alone, so the chooser's menu is wider than an existing
   checkpoint's.

8. **A negative index wraps** (`bin/SymbolField.py`, `slot = int(children[row, left, 0])`):
   plausible, for a malformed pending node.

9. **A new test that may be flaky.** `test_item13_pending_utterance.py` trains 800 unseeded
   Adam steps and asserts within .065. Not run for this.

10. **`doc/ModelLoop.md` cites `cognize()` and an internal `apply()`** that are not in
    `bin/`; the document later calls the names proposed.

## Checked and found in order

No skip or xfail and no fixed seed added; nothing forces `retain`; no new config key; no
live link to `doc/RunLoop.md`; every test link and the three Glossary anchors of
`doc/ModelLoop.md` resolve; `process_state` travels in the loop's state and is restored a
trial, so explore and exploit stay apart; no in-place write that autograd needs.

## Not covered

The whole suite (thirteen of the files of finding 1); any compiled run; the numerical
correctness of `restrict` for `complement` and `connected` and of `boundary_witnesses`;
whether a recycled STM slot can make `same_cue` reuse stale illumination;
`bin/ExtendedRecall.py`, the state-dict change in `bin/Layers.py` and
`bin/OutputOccurrences.py` beyond the one `extend`; the other documents for retired rules
described as live.

## For the standing order of 2026-12-07

Item 1.3's commits add three uses of `_concept_row_of` outside the conceptual space
(`bin/Extension.py` two, `bin/FieldProjection.py` one), written before the order. The count
in `test/test_item135_symbol_access.py` was raised by those three; from here it may only fall.
