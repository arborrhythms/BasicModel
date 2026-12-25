# Local answer credit and aging repairs

Work-in-progress branch based on `634ccf7cc8`. Published at Alec's request
with the following known failures; this is not a passing integration receipt.
No new skips, xfails, relaxed tolerances, or learning-seed pins were added.

## Changes

- Empty benchmark cut-cache arguments remain disabled across subprocesses.
  Validate all cached state keys and tensor shapes before loading; incompatible
  states recalibrate without partially overwriting the live model.
- Settle numeric local credit from the final kept answer's emitted field,
  after successful scoring. Mask nonnumeric/unpainted rows and clear stale
  receipts. Do not send motor readout credit into an unrelated input field.
- Present legacy question prompts through InputSpace after trusted context
  and bounded Sleep. Restore runtime trust even on failure. Preserve the
  existing delayed-recall protocol.
- Assess age-six XOR using the same text student's scalar responses to all
  four pairs, retaining the strict MSE < 0.20 bar.
- Successful partial binds pay round cost rather than a failure penalty.
  Completed roots retain answer settlement. MTM checkpoint and resize paths
  now use the graph-owned bind store that live inference actually reads.
- Credit each painted percept against target bytes at its canvas position,
  including placed targets and silent attempted strokes. Multiword components
  can teach the motor response even without a whole-answer temporal candidate.
  Targets enter only after the response; emitted bytes are not substituted.

## Verification

| Selection | Before | After |
|---|---:|---:|
| Indexical prerequisites + intensity | 12 passed, 2 failed | 13 passed, 1 failed |
| Fragment credit + cache + bind discrimination | not collected | 13 passed |
| Identity/hierarchy + indexical + Teacher + same-student XOR | not collected | 59 passed |

The remaining intensity failure is `test_output_intensity` checking
`cost.requires_grad`. Learning is local, without autograd: the readout moves
and `test_a_text_model_answers_an_intensity` now passes. The attachment
assertion is stale and remains unchanged in this branch. Indexical tests pass
6/6. The spoken-request integration test also fails on untouched `634ccf7cc8`.

A saved age-one student's selected space had a negative motor response,
clamped to zero; the decoder itself correctly emitted byte 32. With positional
credit, ordinary teaching produced exact `This is.` after nine presentations,
retained through presentation 24. This diagnostic is not held-out certification.

The requested `aging_harness.py --model data/MM_early.xml --target 22.0
--epochs 2` run still certifies and reloads age **1.00**, with Felix first unmet:
Felix **10/11**, two-word echo **0/6** (`nul_separator:6`), This is Felix **0/2**.
Question conditioning still lacks a local writer, and the single-output motor
path bypasses the conceptual-root conditioner. These barriers are not fixed.

The unchanged speed gate threshold is **290.98 w/s**. Runs used
`make -o .venv/.installed-bin speed_gate`, skipping only dependency reinstall:

| Source | Steady words/s | Rebuilds | Result |
|---|---:|---:|---|
| Untouched base | 288.57696 | 0 | failed threshold |
| Repairs before positional credit | 286.99111 | 0 | failed threshold |
| Final source | 225.34258 | 0 | failed threshold |

No MLX page-construction host-read violation was reported. Other jobs were
active; final measured load averages were approximately 11.5–12.5. This does
not convert a failed gate into a pass. The full repository suite was not run.
`git diff --check` passed.

## Bind findings

Markov mention lag was already repaired by `ec65dd16ff`: rank newer live
mentions rather than subtracting chain ticks. Its regression passes.
`BindTargetCritic` currently learns normalized membership, not Q-cost values;
its score expectation cannot replace outer cost without changing that meaning.
For actual inner settlement costs, dropping the additive round charge lowers
targets by 1/64 = 0.015625 before clamping. The additive default remains; no
broad non-additive learning trial is claimed.
