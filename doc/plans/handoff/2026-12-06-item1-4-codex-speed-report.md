# Item 1.4 test speed and regression report

The handoff baseline is `a5f47b11e0`. Cache implementation and tests are in `67bea2641b`.

## Taught-cut cache

The lesson still runs through `teach()` on a cold build. After it passes both word and closing-mark checks, the builder saves the CPU tensors `atom_level` and `members` under `~/.cache/basicmodel/taught-cut/<sha256>.pt`. Each process computes the key from its checkout. A per-key file lock serializes misses. The writer closes a temporary file in the cache directory and atomically replaces the target. A reader checks the embedded key and SHA-256 payload checksum before invoking the tensor-only PyTorch loader.

The key covers the relative names and file contents of every Python file under `bin/` and every top-level `test/*.py`. This includes the teacher, its eager reading fixture, the canonical model factory, and its imported benchmarking helper. Under `data/` it includes top-level XML, XSD, grammar and JSON files and the contents of `lessons/` and `assessment/`. The factory reads `BasicModel.xml`, loads `model.xml` defaults and validates against `model.xsd`. It derives its temporary point-only grammar from `complete.grammar`. The default configuration names `grammar_wording.json`, and operator availability reads the age chart. The lesson presents its own strings and disables checkpoint loading.

The runtime component includes Python, OS release and architecture, PyTorch version and build configuration, NumPy version, default tensor dtype, thread counts, deterministic-algorithm setting, and the model and numerical environment prefixes listed in `_cache_key`. Building is unseeded. A cache hit reuses one successful realization.

**Stale-file and race checks.** Eight local tests passed. Seven parametrized changes independently covered model code, canonical XML, XSD, grammar, age chart, fixture and teacher source. Each copied an old file to the new key’s filename and made deserialization fail the test if called. The worker rebuilt it and a subsequent call loaded the replacement. The eighth test exercised concurrent misses. A separate check with two spawned Python processes observed one builder and identical loaded values.

## Compose deadline

`test_shared_stack_contract_allows_unary_until_the_deadline` passed on `5d433aaa70` and failed at its child `4d535444b2`, “a unary rule leaves its node over the entry it read”. The chooser still took three unary operations followed by the required binary operation. The fixture starts with two leaves in a four-node pool. The first two unaries consume its two free nodes. The third unary and final binary cannot allocate a parent, so `STMChunks.apply_choice` leaves depth at two. A diagnostic allocation of six nodes with the same two-entry vine passed the original four-round assertions. No model change is required to demonstrate the cause.

There was an earlier occurrence of the same depth symptom at the original tree conversion, `2f21fdef62` (parent `cc14bd1757` passed). The test passed again by `423315851e`. The parent/child check above identifies the regression still present on this branch.

## ArborStudio cold-build result

On ArborStudio (Python 3.12.13, PyTorch 2.15.0), the unmodified lesson exhausted all 528 presentations in **5,047.52 seconds** of wall time. It segmented *the cat.* as `[(0,3), (3,4), (4,7), (7,8)]` but segmented *the cat?* as `[(0,3), (3,4), (4,8)]`. The question mark was still attached to the word. The cache directory contained only the lock file after pytest exited. No partially trained model was published. This time is the single cold-build probe, not the six-file benchmark.

## Trust profile independent of cut setup

`test_item18_trust.py::test_52_resubmission_appends_without_changing_trust_or_summing_existence` passed under cProfile on ArborStudio (157.48 s reported by pytest). This test exercises the trust model’s training and storage paths without invoking `taught_cut()`. These are its ten largest entries by own time; the full-file profile is a separate measurement.

| Own seconds | Calls | Function | Principal direct callers |
|---:|---:|---|---|
| 10.82 | 3,690,024 | `torch.where` | `STMChunks.clear`, the state mask in `SentenceAttends._push`, `STMChunks.write` |
| 7.10 | 3,426 | `Language._distinct_departures` | operation selection `forward` |
| 6.98 | 1,100,783 | `Tensor.gather` | `Expectation.match_symbols` (5.28 s), `_distinct_departures`, `ReferenceContext.composition_orders` |
| 6.80 | 33 | autograd engine `run_backward` | PyTorch `_engine_run_backward` |
| 4.85 | 11,991 | `Expectation.match_symbols` | `symbol_activations` |
| 3.42 | 12,868 | native `torch.cdist` | `torch.functional.cdist` |
| 3.36 | 309,916 | `Tensor.all` | `_distinct_departures`, `Generative.observe`, `CandidateGrowth.unpromoted_offers` |
| 3.06 | 3,426 | `ReferenceContext.composition_orders` | `Language.choose_operation` |
| 3.04 | 10,024 | `SigmaPi4.cgls_solve_free` | `_compact_back`, `back` |
| 2.91 | 523,802 | `torch.cat` | `Memory.set_state`, `RowTime.compared`, operation selection `forward` |

## Initial benchmark with the original lesson

The six-file uncached run on ArborStudio used two workers with `--dist loadfile`. It was stopped when the varied lesson was approved so the timed runs could use identical examples. The original lesson's failed cold probe gives no warm time or six-file comparison. The storage tests above exercise key checking and concurrency with controlled tensors.

## Varied closing lesson

The revised lesson presents each word before a space and before punctuation within a four-row group. The mark alternates across readings of each group. Neither marked probe, *the cat.* or *the cat?*, occurs in the closing examples. Both probes still require a boundary before punctuation. The fixture uses unlabeled input and makes no assertion about Π or whether the readings have the same concept.

A replay of the perceptual boundary updates separated the two words after 96 pair presentations and passed both closing probes after 48 marked presentations. The ArborStudio benchmark uses the full model and gives the same revised examples to the original in-process teacher and the disk-cached teacher.

## Full-model build of the varied lesson

The full teacher passed the word boundary and both held-out punctuation checks on ArborStudio. Building and publishing the two tensors took **768.77 s**. This cold build was timed separately from the warm six-file run.

The successful build used 192 presentations. Two new Python processes then called `taught_cut()` with the builder replaced by an assertion that would fail on a miss. They loaded the same key in 0.067 s and 0.062 s, including hash computation and deserialization, excluding interpreter and module startup. Both returned CPU tensors shaped `(265,)` and `(9, 256)`. These measurements isolate fixture lookup from the six-file suite's other work.

## Six files on ArborStudio with the varied lesson

Both runs used two pytest workers, file-level scheduling and two numerical threads. The uncached run retaught per process. The warm run started with the file from the successful cold build.

| Cache | Wall seconds | Cases | Outcomes |
|---|---:|---:|---|
| Off | 3,011.09 | 40 | 12 failure, 27 passed, 1 skipped |
| Warm | 1,004.60 | 40 | 11 failure, 27 passed, 2 skipped |

The uncached-to-warm wall-time ratio was **3.00×**.

Outcomes differed for the following cases. One unseeded comparison cannot attribute a difference to sharing a build.

- `test.test_item17_looks::test_32a_untaught_a_request_for_a_short_word_lights_the_longer_run` — failure uncached, skipped warm.

Cases that failed in both runs

- `test.test_item14_interpret_uncompiled::test_interpret_makes_its_node_in_the_loop_and_is_computed_at_done` (failure)
- `test.test_item14_symbolize::test_interpret_sits_above_symbolize_and_symbolize_above_a_word` (failure)
- `test.test_item14_symbolize::test_the_same_two_take_a_word_to_its_object_and_an_object_to_its_word` (failure)
- `test.test_item14_tree_operators::test_a_row_that_never_acts_has_its_whole_tree_painted_at_the_close` (failure)
- `test.test_item14_tree_operators::test_act_taken_by_a_round_paints_the_root_alone` (failure)
- `test.test_item14_tree_operators::test_act_then_next_then_act_paints_two_entries_in_turn` (failure)
- `test.test_item14_tree_operators::test_drop_taken_by_a_round_removes_the_root` (failure)
- `test.test_item17_looks::test_15_what_the_request_learns_of_the_what_and_a_word_present_by_degree` (failure)
- `test.test_item17_looks::test_40_a_literal_enters_only_under_a_rule_that_takes_it` (failure)
- `test.test_item17_looks::test_41_a_sentence_whose_trees_do_not_reduce_is_written_as_silence` (failure)
- `test.test_item18_expect::test_81_expectation_restores_the_omitted_native_word` (failure)

## Full trust file with the varied lesson and warm cache

ArborStudio ran the entire trust file under cProfile in 3,143.65 wall seconds. Outcomes were 10 error, 1 failure, 3 passed. Own time excludes callees. Callers are ordered by own time attributed to each incoming call.

| Own seconds | Calls | Function | Principal direct callers |
|---:|---:|---|---|
| 217.58 | 106,293,068 | `<built-in method torch.where>` | `Memory.py:501 clear`, `SentenceAttends.py:620 <lambda>`, `Memory.py:483 write` |
| 199.20 | 745 | `<method 'run_backward' of 'torch._C._EngineBase' objects>` | `graph.py:1100 _engine_run_backward` |
| 133.21 | 31,175,466 | `<method 'gather' of 'torch._C.TensorBase' objects>` | `Expectation.py:401 match_symbols`, `ReferenceContext.py:139 composition_orders`, `Language.py:7027 _distinct_departures` |
| 118.83 | 97,153 | `Language.py:7027 _distinct_departures` | `Language.py:7346 forward` |
| 82.93 | 97,153 | `ReferenceContext.py:139 composition_orders` | `Language.py:12487 choose_operation` |
| 69.02 | 338,909 | `Expectation.py:401 match_symbols` | `Expectation.py:374 symbol_activations` |
| 65.24 | 289,376 | `SigmaPi4.py:58 cgls_solve_free` | `SigmaPi4.py:1101 _compact_back`, `SigmaPi4.py:1013 back` |
| 55.25 | 8,753,812 | `<method 'all' of 'torch._C.TensorBase' objects>` | `Language.py:7027 _distinct_departures`, `CandidateGrowth.py:323 unpromoted_offers`, `Generative.py:556 observe` |
| 51.01 | 37,641,895 | `<method 'index_select' of 'torch._C.TensorBase' objects>` | `Layers.py:5341 unit_apply`, `SigmaPi4.py:51 unit_apply_t`, `ConceptSpread.py:254 _carry_lanes` |
| 48.62 | 368,650 | `<built-in method torch.cdist>` | `functional.py:1483 cdist` |
