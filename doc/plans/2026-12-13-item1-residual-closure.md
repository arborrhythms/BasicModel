# Item 1.0 and 1.1 CPU checks, December 13

Branch `codex/item1-residual-closure` starts at `f91e47f95a`. These are focused CPU results. Curriculum, accelerator throughput and full-suite certification are separate work.

## Findings

* The original sentence run passed 16 of 18 tests. Hidden byte admissions changed the key of an already visible atom. Atom keys now depend on the part itself. The motor objective also lost its gradient to the live symbols between rounds. Carrying those symbols exposed an undefined zero RMS derivative, now handled by the vector norm.
* A small projection saved the old bank for backward and reproduced the version error after a derived row lookup. Ordinary differentiable lookups now return the derived row without publishing it into the bank. The explicit refresh and offline reads still publish. The sentence decoder holds a stable copy for backward.
* The STM fullgraph loop passed on the base CPU environment. Deposit now copies the two untouched row tensors explicitly. The regression checks storage independence and input preservation as well as the compiled loop.
* An unassigned receptive row could act as a shared graph witness. Extension filters provisional responses, retains the seed, and pools distinct matched identities independently for the vector comparison. Scalar Sigma writes now reach both live routes with the selected polarity. Refinement can use lower-order witnesses before another saturation. Training fixtures isolate their two primitive readers and optimize the active route tensor. Existing assertion thresholds are unchanged.
* Thought reads both lanes of a stored relation first. A taxonomy path bounds geometric containment, and a counter-witness contributes independently. A bounded search with no witness retains the geometric read and reports incompleteness. `has-a` reverses member and whole. `exist` uses an occurrence or the trusted extension. `intuit` projects the selected premise to the learned basic field and publishes only with an open prediction. See [the operator catalogue](../OperatorCatalogue.md) and [the attention boundary](../Attention.md#residual-into-attention).
* Training calls Sleep after the trials unless the final checkpoint owns the pre-save pass. Serving calls it once at startup before compilation. The conceptual space exposes luminosity, consistency and contradictions on the current truth layer. Sleep synchronizes the truth layer before reading it. The Wikipedia fixture checks contradiction handling and trust conservation.

## Verification

Use `BASICMODEL_DEVICE=cpu RUN_SLOW=1 RUN_SLOW_FRACTION=1 RUN_LARGE=1` with `python -m pytest -q -rs --tb=short`. No training seed was supplied.

The sentence suite passed **18/18 in 352.21 s** on the final checkout. Together the two commands passed **90/90** with zero skips or expected failures. Timing includes fixture teaching and cache waits.

The combined run passed **72/72 in 64.78 s**, including seven graph cases, twelve refinement cases, two STM pipeline cases, twelve Sigma cases, fourteen new regressions and eight direct recall cases. Recalled tree validation now uses the public conceptual inventory reader. The symbol-access check passed with its original limits.

```sh
export BASICMODEL_DEVICE=cpu RUN_SLOW=1 RUN_SLOW_FRACTION=1 RUN_LARGE=1
python -m pytest -q -rs --tb=short \
  test/test_graph_idea_homomorphism.py \
  test/test_refine_raise.py \
  test/test_peer_pipeline.py::test_functional_stm_state_is_fullgraph_while_loop_safe \
  test/test_peer_pipeline.py::test_functional_stm_push_matches_owner_commit_and_preserves_masked_rows \
  test/test_sigma4.py \
  test/test_item1_residual_closure.py \
  test/test_sleep_wikipedia_trust.py \
  test/test_item18_shared_expectation.py \
  test/test_item6_2_thinking.py::test_pair_argument_and_conceptual_extent_keep_both_lanes \
  test/test_item18_operators_a.py::test_74_is_whole_is_the_converse_part_read \
  test/test_item18_completion.py::test_empty_intuition_does_not_close_an_open_question \
  test/test_item18_extend.py::test_40_signed_existence_is_maximum_and_analogy_is_separate \
  test/test_grammatical_query_vps.py \
  test/test_item18_trust.py::test_55_served_truths_forget_nothing_and_sleep_brings_the_store_down \
  test/test_item135_symbol_access.py::test_no_file_outside_the_conceptual_space_gains_an_access_by_concept \
  test/test_item10_direct_recall.py
python -m pytest -q -rs --tb=short test/test_sentence_path.py
```

## Additional baseline comparison

The separate `test/test_arithmetic_isolation.py` run passed 3/5. Both parameterizations of `test_numeric_and_renamed_sentence_paths_keep_oracles_out` found a missing sentence state at line 125. The same two failures and three passes occurred on an unmodified archive of the branch point with the same CPU settings. No synthetic sentence state was added. The three passing checks include the supervised update and the two relation queries.
