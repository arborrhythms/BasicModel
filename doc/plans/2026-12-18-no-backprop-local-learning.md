# Implementation Spec: Zero-Backprop Local Learning (Inference-Mode Learning for ExecuTorch MLX)

**Status:** Assigned to Codex on branch `codex/no-backprop-local-learning`, branched from `origin/main` (`9f87fae7e1`, which integrates `Sigma/Pi everywhere`, `claude/clean-slate-baseline`, and `codex/steady-sparse-brick` with `singlePump=true` default).
**Parent proposal:** [Local Sigma/Pi learning and one-step Bellman credit](2026-12-17-local-learning.md). This spec operationalizes and completes it against the exact remaining autograd and optimizer inventory on `9f87fae7e1`, with the architectural target of **running both inference and learning under `torch.no_grad()` / `torch.inference_mode()` so the trained single-pump step can be lowered to the ExecuTorch MLX backend on Apple Silicon**.

---

## 1. End-State Architectural Invariant

Under a new config flag `training.noBackprop` (default `false` in [model.xml](../../data/model.xml) / [model.xsd](../../data/model.xsd) during implementation; promote to `true` ONLY after all Stage 4 quality, `age_gate`, and ArborStudio speed gates pass):

1. **Zero PyTorch autograd:** The entire learning lifecycle — `BasicModel.runBatch`, `runEpoch`, [Teacher](../../bin/Teacher.py) admission/practice, `Consolidation.present_ltm` (Sleep), and `make age_gate` — executes with `torch.is_grad_enabled() == False` (`torch.no_grad()` / `torch.inference_mode()`), zero calls to `.backward()` or `torch.autograd.grad()`, and zero `requires_grad=True` parameters.
2. **Zero PyTorch Optimizer:** `BasicModel.getOptimizer()` returns a lightweight `LocalLearningSession` (or `None`-optimizer handle) — no `torch.optim.Optimizer`, no Adam first/second moment buffers, no `GradScaler`, no [GradientProjection](../../bin/GradientProjection.py).backward.
3. **ExecuTorch MLX lowering readiness:**
   - All per-pump state, pending Bellman transitions, and local update accumulators live in fixed-shape device tensors (no Python `.append()` inside `torch.cond` / `torch.while_loop`, no [BreakPacket](../../bin/BreakPacket.py) violations: keep `0 / 1 / 0` native ATen host reads and `0 / 0 / 0` solves).
   - Every parameter update happens in-place (or via functional state update) from explicit forward/reverse local targets at brick commit time, gated on a sound `BreakPacket` (a failed/rejected brick leaves parameters and statistics unchanged).

---

## 2. Exact Remaining Autograd & Optimizer Inventory on `9f87fae7e1`

A live audit of [BasicModel_dev4096.xml](../../data/BasicModel_dev4096.xml) (`inverseSigmaPi=true`, `singlePump=true`) shows **4 autograd plumbing sites** and **72 remaining optimizer-owned parameters (2,111,835 elements) + lazy `SignedSigmaMap` heads**. Every single one must be accounted for under `noBackprop=true`:

### A. Four Autograd Plumbing Sites to Replace

1. **`_LocalBridge` in [InverseLearning.py](../../bin/InverseLearning.py) and [SigmaPi4.py](../../bin/SigmaPi4.py):**
   - Currently uses `torch.autograd.Function` solely to carry output error `err_y` backward into `_inverse_receipt.grad` before `InverseSession.commit()`.
   - **Replace with:** Explicit no-grad forward/reverse target-difference receipts. Each `SigmaPi4Layer` records its matched `(x, y)` summary (fixed-size device accumulator buffer, never a Python list inside `torch.cond`), receives an explicit desired output `t` (or error `Δy = t - y`) from its consumer/descent, updates its own local accumulator, and propagates `x_target = x + G(t) - G(y)` (or `Δx = G(t) - G(y)`) one hop upstream using its maintained inverse `G`.
   - **Restore exact paired `Pi4.reverse` (now cheap without autograd tape):** Invert the pole sum through `|W|⁺` and pole difference through `W⁺` with **weight-version-cached** inverses. Previously Claude reverted this in `1ac3782a93` only because recomputing the second inverse under autograd inflated `test_motor_layers_read_cognition_once_per_stage[2]` from 6.3 to 9.9 GB; without autograd saved tensors and with cached inverses, memory stays well below the 8 GiB worker limit and fixes `test_motor_cortex.py [uncut]`.
   - **`torch.cond` HOP purity in [SigmaPiOperator.py](../../bin/SigmaPiOperator.py):** In `Operator.forward`, replace `self.samples.append(...)` with a fixed device accumulator (or guard/disable list mutation when `torch.compiler.is_compiling()` / inside `torch.cond`) so `--sparse-graph` never triggers `UncapturedHigherOrderOpError: HOP: Unsafe side effect`.

2. **[GradientProjection.py](../../bin/GradientProjection.py) and [Models.py](../../bin/Models.py) (`_backward_training_loss`, `optimizer.step`):**
   - Replace with `LocalTrainingStep` inside `torch.no_grad()`:
     - Keep separate local proposal accumulators per objective (`R` reconstruction, `A` answer/output, `E` expectation, `Q` attention Bellman) on any shared parameter so objective-ownership accounting (`conflicts == 0` / opposing-component projection at shared rows) is preserved without `autograd.grad`.
     - Validate all finite checks, support masks, factor conditioning, and `BreakPacket` soundness BEFORE applying proposals (atomic commit; zero mutation on rejected brick).

3. **[ViterbiCredit.py](../../bin/ViterbiCredit.py) and [SentenceAttends.py](../../bin/SentenceAttends.py) (`_viterbi_critic_loss`, policy/entropy/idle losses):**
   - Retire differentiable policy-gradient, critic-regression, entropy, and idle losses under `noBackprop=true`.
   - Implement **one-step Bellman cost learning** ([local learning proposal](2026-12-17-local-learning.md)):
     - Predict comparable scalar action costs `Q(s, a)` for every legal action (lower is better), masking illegal actions before taking the minimum.
     - Keep one fixed-shape pending decision record per active lane on device: `(episode_id, chosen_action, predicted_cost, immediate_cost, saved_local_features)`.
     - On transition to `s_next`:

```text
continuation = 0                                  if terminal
             = min_{legal a'} Q(s_next, a')       otherwise
target       = immediate_cost + terminal_cost + γ * continuation
δ            = target - Q(s, chosen)
```

     - Never bootstrap across a sentence reset; drain closed lanes independently; handle delayed end-of-brick answers with a bounded `(lane, segment)` final record; preserve exploration over legal actions and record action coverage.
     - Teach ONLY the chosen action's readout row and local attention features from `δ` with the normalized local delta rule (zero derivatives through `min`, action selection, operator, next state, or earlier pumps).

4. **`present_ltm` / Sleep in [Consolidation.py](../../bin/Consolidation.py):**
   - Replace all 4 `torch.autograd.grad(...)` calls with the same no-grad local inverse / normalized delta-rule updates (this also unblocks `test_item13_reciprocal_naming.py` under `inverseSigmaPi=true`).

### B. Local Update Rules for All 72 Remaining Optimizer Parameters + Lazy Heads

Every parameter group below must have either a **no-grad local update rule** or an **explicitly documented fixed/non-learning role** (verified by ablation):

| Subsystem | Exact Parameters on `dev4096` (72 total + lazy) | Local No-Grad Replacement |
|---|---|---|
| **1. `FieldReadout` & lazy `SignedSigmaMap` heads** | `field_readout.{weight, bias, anonymous}` (16,225); lazy `question_conditioners`, `ltm_attention.{query,key,value,out}`, `verb_readout`, `_lex_gate` | Normalized delta rule on witnessed input `x` and target `t`: `ΔW = η (t - y) xᵀ / (ε + ‖x‖²)`, `Δb = η (t - y)`. Propagate local residual `x_err = Wᵀ (t - y)` (or `M (t - y)`) into `order_zero` / `ConceptualField` so supervised answers and numeric XOR readouts train `order_zero` with zero autograd. |
| **2. `AttentionNetwork`, `LookNetwork`, `MLPTransformChooser`, `PrimedSymbolReader`, `ReferenceClose`, `category_embedding`** | `attention_network.{idle_head, idle_bias, progress_idle, pending_gain, progress_menu}` (490); `look_network.{ask_bias, ask_against_bias}` (2); `chooser.{tool_embedding, menu_embedding, generate_embedding, menu_head, seat_match, flag_weight, prefix_projection}` (65,305); `answer_attention.{space_bias, consume_gate}` (7); `reference_close.policy` (14); `category_embedding.weight` (336) | Driven directly by Bellman TD error `δ` (`AttentionNetwork`, `MLPTransformChooser`, `ReferenceClose`) and witnessed fixation/expectation target error (`LookNetwork`, `PrimedSymbolReader`). Propagate local reverse error `Δx = G(t) - G(y)` cleanly past the `SigmaPi4Layer` stacks into `tool_embedding`, `generate_embedding`, `sp_trunk`, and look `encoder` — eliminating the `localBoundaryCut` starvation bug flagged in [todo.md](../../todo.md). |
| **3. `MotorNetwork` & `SparseMotor`** | `motor_network.{tail_scale, proprio_scale, stm_scale, selection, temporal_selection, select_bias, emit_bias, where_scale, where_bias}` (27,523); `motor_network.sparse.{pi, sigma, tonic}` (17,884) | Direct witnessed stroke / echo target error (`target - emitted`) at `GraphPump.act`, updated via normalized local outer product / delta rule on active emitted strokes, plus one local reverse hop through exact cached `Pi4.reverse` into `tail_scale`, `proprio_scale`, and `stm_scale`. Keep silence mask (unissued strokes produce zero update). |
| **4. Sensory / Perceptual Codebooks & Place/Time Tables** | `perceptualSpace._owned_bases.what.W` (262,144); `place_entries.{where,when,state}_entries` (73,728); `byte_fallback.byte_codebook` (32,768); `primitive_properties.members` (2,304); `wholeSpace.atom_level` (265) | Local reconstruction rule on witnessed active rows only: `Δw_r = η (observed_r - reconstructed_r)` followed by existing unit-ball / orthogonality retraction (`normalize()` / Newton–Schulz). Gate `byte_codebook` and `what.W` with an ablation comparing local update vs frozen coordinates. |
| **5. `LaneKernel` & `LinearLayer`** | 8× `meaning_kernel.{log_scale, context, bias}` (1,612,800); 4× `conceptualSpaces.*.layers.4.sigma.layer.{W, biasWeight}` (40) | Local target-difference rule on each witnessed rule composition `(lhs, rhs) -> composed` vs downward target; `LinearLayer` uses the exact same normalized delta rule as `SignedSigmaMap`. |
| **6. `SigmaPi4Layer`, `SparseSigma4`, `OrderFieldPi`, `ActivationPredictor`** | Already locally updated by `InverseSession` | Replace `_LocalBridge` autograd receipts with direct no-grad `(x, y, t)` receipts; accumulate in fp32 on device; keep Oja/Sanger frame updates + Newton–Schulz retraction + single writer per weight version. |

---

## 3. Phased Delivery Order (Change One Mechanism at a Time)

Do NOT rip out everything in one blind commit. Land and verify in four stages on `codex/no-backprop-local-learning`:

### Stage 1: No-Grad Receipts & Exact Cached `Pi4.reverse`
- Replace `_LocalBridge` (`torch.autograd.Function`) with explicit no-grad forward/reverse receipt accumulation under `noBackprop=true`.
- Restore exact paired `Pi4.reverse` (`|W|⁺` on sum, `W⁺` on difference) with weight-version-cached inverses (zero autograd tape).
- Fix `Operator.forward` (`self.samples.append`) so `torch.cond` never errors on side effects under `--sparse-graph`.
- **Unit tests:** One-stage exact error shrinkage (`1 - η ‖x‖² / (ε + ‖x‖²)`), zero activity, disputed evidence, rank-deficient map, and `test_motor_cortex.py [uncut]` passing under 8 GiB RAM.

### Stage 2: One-Step Bellman Cost Learning for Attention + Chooser + Look
- Implement device-resident pending decision state and one-step TD cost update for `AttentionNetwork`, `MLPTransformChooser`, `LookNetwork`, `ReferenceClose`, and `PrimedSymbolReader` (including local reverse error flow into `tool_embedding`, `generate_embedding`, and look `encoder`, fixing `localBoundaryCut` starvation).
- **Unit tests:**
  - Deterministic 4-decision chain (`γ = α = 1`, unit terminal cost, zero init): first decision reaches cost `1.0` on encounter 4.
  - Branching alternatives, irreversible transitions, delayed answers, illegal-action masking (never `0 * inf`), mixed lengths, cutoff/rollover isolation.
  - `test_output_walk.py` / `test_constituent_lesson.py` wait lesson verify `tool_embedding` and `generate_embedding` change under `noBackprop=true`.

### Stage 3: Remaining Local Writers & Guardrail Suite
- Wire local no-grad updates for all 6 subsystems in §2B and `Consolidation.present_ltm`.
- Add `training.noBackprop` config switch (default `false` in [model.xml](../../data/model.xml) until Stage 4 gates pass) and `LocalLearningSession` (zero `torch.optim.Optimizer`, atomic commit on sound `BreakPacket`, rollback/no-op on rejected brick, clean checkpoint save/reload ignoring legacy optimizer state with explicit log).
- **Guardrail test (`test/test_no_backprop_everywhere.py`, NO fixed seeds, NO skips):**
  - Monkeypatch `torch.Tensor.backward`, `torch.autograd.grad`, and `torch.optim.Optimizer.__init__` to raise `AssertionError("autograd/optimizer forbidden in noBackprop mode")`.
  - Run under `torch.inference_mode()` (or `torch.no_grad()`):
    1. Full [BasicModel_dev4096.xml](../../data/BasicModel_dev4096.xml) training brick (`math_chain`), verifying expected parameters genuinely change and rejected `BreakPacket` changes none.
    2. `numeric_xor` (`FieldReadout` + `order_zero`) converging with exact reconstruction (`< 1e-6`).
    3. `MotorNetwork` / `SparseMotor` stroke learning.
    4. `Consolidation.present_ltm` Sleep replay (`test_item13_reciprocal_naming.py`).
  - Add an **ExecuTorch export readiness smoke test** verifying that one compiled/functional single-pump ascent + decision + descent + local-accumulator update step traces cleanly with `torch.export.export(..., strict=False)` (or documents the exact remaining op blockers in PyTorch 2.15) with zero autograd nodes in the exported FX graph.

### Stage 4: ArborStudio (`MPS bf16`) Quality, Age-Gate & Speed Verification
Compare `noBackprop=true` vs `noBackprop=false` control (`9f87fae7e1`) on `ArborStudio.local` (`MPS bf16`):

1. **Age admission gate (`make age_gate` with `noBackprop=true`):** Reload-certify **`age 1.00`** across at least 3 fresh independent runs (recall 8/8, form recognition 8/8, echo 19/19, Felix >= 10/11) in `<= 109s`.
2. **Host-boundary & solve audit (`test/probe_brick_host_boundary.py --aten-census --solve-audit`):** Both `B=8 S=1` and `B=16 S=4` (`--tree-pump --sparse-graph --no-branch-on-choice`) must report **`0 / 0 / 0` solves**, **`0 / 1 / 0` reads**, **`0` steady graphs**, and peak driver memory `< 10.66 GiB`.
3. **Throughput & learning comparison (eager AND `MODEL_COMPILE=inductor` max-autotune):** Report brick 0, brick 1, `sent/s`, `words/s`, `Attends.run`, local update/commit time, `alloc/driver MiB`, and held-out reconstruction / answer accuracy vs `9f87fae7e1` (`1.355`–`1.580 sent/s` at `B=8 S=1`, `2.102`–`2.671 sent/s` at `B=16 S=4`).
4. **[Assessment.py](../../bin/Assessment.py) (`--model data/BasicModel_dev4096.xml --age`):** Must not regress against `9f87fae7e1` (`1.21 sent/s`, `age 0.0`, `chart_speed 0.59`).
5. Record both policies and any remaining blockers in [Testing.md](../Testing.md) and [todo.md](../../todo.md). Keep the current default until all four gates and the Item 1.0 held-out learning checks pass.

### Item 1.0 exit requirement — local learning only

The Item 1.0 integration branch implements the switch and removal together for
ArborStudio verification. Its receipts supersede the rollout order below.
The historical control must be run in its own checkout. The live model rejects
explicit false and accepts omission or true. Keep the last comparison commit and its measurements as the historical autograd control.

1. **Make local learning the default.** After Stage 4 approval, set `training.noBackprop=true` in [model.xml](../../data/model.xml), the [schema](../../data/model.xsd) and every missing-setting fallback, including Model and Attention. Run Teacher, Assessment, the numeric CLI and the brick benchmark without XML or command-line overrides. Verify that omission and explicit true select the same local learner on fresh construction and reload. Repeat the age and held-out gates. For [XOR](../../data/XOR_exact.xml), check each input before display rounding, with output MSE below 1e-6 and reconstruction MSE at most 1e-12.
2. **Remove the obsolete training path.** Once the default passes, delete the production autograd trainer, its optimizer and scaler plumbing, and the runtime branches that select it. Migrate recipes, scripts and tests off the selector. Accept legacy true settings as redundant during migration and reject explicit false with a clear migration message. Load compatible checkpoint weights, report discarded legacy optimizer state and verify resumed local updates. Keep mathematical gradient checks independent of production training.
3. **Prove removal.** Run the same gates again with the old trainer absent. Fail the training regression if a brick calls backward, requests autograd gradients or constructs a legacy optimizer. Verify a sound brick updates the intended parameters and a rejected brick changes none. Record the default-switch and removal commits separately in [Testing.md](../Testing.md).

---

## 4. Non-Negotiable Constraints
- Never add fixed seeds (`manual_seed`), `@pytest.mark.skip`, `@pytest.mark.xfail`, or loosened tolerances in tests.
- Never introduce `nn.Linear` on any active path (`test/test_sigma_pi_everywhere.py` must stay green).
- Zero new `_concept_row_of(` calls outside `CONCEPTUAL`.
- Require the Stage 4 receipts before landing the local-only branch.
- Record all exact commit SHAs, test counts, ArborStudio MPS measurements, and ExecuTorch export graph findings in [Testing.md](../Testing.md).
