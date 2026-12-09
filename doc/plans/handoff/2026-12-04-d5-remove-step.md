# D5 (iv), unfinished: the Python `step()` path removed

`2026-12-04-d5-remove-step.patch` applies to `item1-4-single-stage` at the commit that adds
this file (`git apply`). It does not stand yet; what it does and what is left:

## What it does

- `Looks.run` (`bin/SentenceAttends.py`) takes `_run_compose_loop` whenever the packed grammar
  is given (`compose_state`), eager or compiled; without it, the budget's rounds of
  `_advance_round`. `Looks.step` is removed.
- In `_run_compose_loop` the compiled path keeps `torch.while_loop`; eager runs the same
  `condition` and `body` in a Python loop. The native loop traces its body with dynamo even
  in eager, so nothing a round calls could be watched per round, and a test's observer that
  appends to a list fails ("Mutating a variable from outside the scope of this HOP").
- Tests that watched the old eager path are moved to the loop: an arrival is watched by
  wrapping `Looks.compose_state`'s arrive (`packed_arrival`), a percept by
  `ModelAttention.packed_percept` (the old path's `observe_percept` and
  `SentenceField.remember` are not on the loop's path), the unit delay's step back by the
  `previous` the loop hands `mapped_look`, and forced looks by the round's own count
  (`turn`, `state.taken`) instead of `len(self.rounds)` / `len(self.decisions)`.
  `test_item14_one_step::test_b` (by hand with `step`) is deleted; `test_a` reads the
  recorded rounds; `test_item135` no longer watches `torch.while_loop` in eager.

## Results with the patch (targeted files)

Passed: test_item14_one_step, test_item14_single_output, test_loop_of_looks (1-2-3 after
the move; test_10 moved, not rerun), test_item135_sentence_loop, test_item14_not_trying,
test_item17_looks, test_one_attention, test_open_attend, test_item14_full_matrices,
test_item135_look_history, test_item17_request_read, test_item17_places.

Not standing:

- `test_item14_attend_reads_the_stack::test_a`: on the loop's path `alpha gamma` (the
  `nominated_lesson`) is read in one look then `done` (rounds `[0, 1]`); the old eager path
  took two looks. The two paths differ here; the cause is not found. Start at
  `Looks._choose_round` (`left`: `state.limit > rounds.turn`, `(s.live & ~state.accepted)`)
  and `Looks._read_round`'s compiled branch (`scheduled is not None`): compare `left` after
  the first look on both paths.
- `test_item17_reading_memory::test_looks_extend_one_head_and_commit_it_once`:
  `TypeError: 'NoneType' object is not subscriptable`, not yet located.
- `test_interpret_bias::test_fresh_reader_interprets_each_word_once` and
  `test_item14_unit_delay` (three tests): moved as above, not rerun.
- Not run: test_item17_word_said_back, test_item17_echo, test_item18_intuit,
  test_operators_round1, test_form_links, test_explicit_dimensions,
  test_percept_field_compaction, test_postmerge_observers, test_item12_optimization,
  test_whole_path_repairs, test_item17_carry_down_trial, test_item17_tree_attend_trial.
