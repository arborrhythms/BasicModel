# Decoupled School (`Teacher` / `Assessment`), XML-Configured `nap()`, Always-On Round CSV & `mlx-native` Ring Training

**Status:** Spec (2026-12-28, Alec)
**Base commit:** `3f4c8b10e0` on `main`
**Goal:** Decouple `Teacher` and `Assessment` from `BasicModel` internals so the model runs in its canonical, efficient `mlx-native` loop with zero intrusive monkey-patching, while `Assessment` generates disjoint multimodal XML train/test datasets and performs pure black-box qualification over outputs and the always-on round CSV log.

---

## 1. Architectural Separation

| Component | Responsibility | What it MUST NOT do |
| --- | --- | --- |
| **`BasicModel`** ([Models.py](../../bin/Models.py)) | Runs its canonical `mlx-native` sentence-ring loop strictly from XML config and WikiOracle-style XML datasets on disk (`trust="1.0"`, `<conversation>` boundaries). Exposes `nap()` and unconditional buffered round CSV logging. | No `Teacher`-specific branches, side-car readouts, or ad-hoc hooks. |
| **`Assessment`** ([Assessment.py](../../bin/Assessment.py)) | Generates **strictly disjoint** multimodal `train.xml` and `test.xml` datasets from the mathematical corpus / developmental stages ([SyntheticMath.py](../../bin/SyntheticMath.py), [STEMCurriculum.py](../../bin/STEMCurriculum.py), [AgeChart.py](../../bin/AgeChart.py)). Qualifies saved checkpoints purely black-box via conversation outputs + always-on round CSV. | No `preserved()` memory cloning, no `_sentence_observation` / `_sentence_leaf_positions`, no peeking at `control.rule_available`. |
| **`Teacher`** ([Teacher.py](../../bin/Teacher.py)) | Thin external orchestrator managing students in `output/school/<student-type>/` (gitignored, easily recreated). Feeds `Assessment`'s `train.xml` to a student model using the model's normal `runEpoch` / `mlx-native` path, saves stage checkpoints, and runs `Assessment` qualification. | Never mutates `model._tensor_peer_while_eager`, `model._lesson_batch_size`, `model._thought_document_ends`, `model._legacy_state_gate`, `space._trust`, `control.rule_available`, or injects ad-hoc `model.sleep()` inside micro-batches. |

---

## 2. XML Configuration Options (Model Side)

Reuse existing WikiOracle XML mechanisms wherever they already exist:

1. **Existing `<architecture><trust>1.0</trust>`** and XML dataset entries carrying per-entry `trust="1.0"` and `<conversation>` episode boundaries.
2. **Existing `<SymbolSpace><language><rulesAvailable>...</rulesAvailable>`** to define each student type's / stage's operator menu declaratively in XML instead of `Teacher` mutating `control.rule_available`.
3. **New `<architecture><napping>true|false</napping>`** (default `false`):
   - When `true`, records `ltm_before = len(ltm)` before a sentence/brick and calls `model.nap(row_start=ltm_before, optimizer=optimizer)` right after the sentence/brick closes (online consolidation of the sentence just processed without saving/reloading or running full-LTM `sleep()`).
4. **New `<architecture><training><retainBrickLtm>true|false</retainBrickLtm>`** (default `false` for FineWeb corpus pretraining, `true` for school/conversation training):
   - Controls `self._drop_brick_ltm = not self.retain_brick_ltm` in `BasicModel.runEpoch()` ([Models.py](../../bin/Models.py)) instead of hardcoding `True`.
5. **Existing `<architecture><training><batchSize>` and `<sentencesPerBrick>`** (defaulting to `B=48`, `S=4` for GPU `age_gate` school runs).
6. **Optional path override `<architecture><debugRoundCsv>path</debugRoundCsv>`**:
   - Overrides the output path of the always-on round CSV logger; omitting it uses the model's default run directory path (`<run_dir>/rounds.csv`) and **does not disable logging**.

---

## 3. `nap()` vs `sleep()` Contract

Add `nap(model, *, row_start=None, optimizer=None, clarify=False)` in [Sleep.py](../../bin/Sleep.py), exposed as `model.nap(...)` on `BasicModel` beside `model.sleep(...)`:

- Consolidates **only** the newly written MTM entries (`PerceptCollections.consolidate(cs)`) and newly appended LTM rows (`row_start .. len(ltm)`, i.e., the sentence(s) just processed) via a sliced `Consolidation.present_ltm(..., start_row=row_start)` ([Consolidation.py](../../bin/Consolidation.py)) + `cons.run_on_space(..., max_repeats=1, clarify=clarify)`.
- Does **not** replay historical LTM (`0 .. row_start`).
- Does **not** invoke `Forgetting.sleep_pass`.
- Defaults `clarify=False` so it never runs `suggest_clarifications` (`model.reverse()`) during online training.
- Preserves **O(1)** cost per sentence regardless of total LTM size.

---

## 4. Model-Side `mlx-native` Supervised / Conversation Ring

Lift the restrictions blocking school training on `MLXTraining.run` ([MLXTraining.py](../../bin/MLXTraining.py), [NativeScan.py](../../bin/NativeScan.py), [ContinuousBrick.py](../../bin/ContinuousBrick.py)):

1. **XML dataset reader in [data.py](../../bin/data.py):**
   - Load `Assessment`-generated WikiOracle-style XML files (`<conversation>` / `<turn trust="1.0">` with text + optional `32×32×1` scene and expected response/target).
   - Treat `<conversation>` boundaries as hard EOS resets so STM and `perceptDelay` reset cleanly between independent items.
2. **Supervised/conversation streams in `BasicModel.runEpoch()` ([Models.py](../../bin/Models.py)):**
   - Remove the restriction that rejects `has_supervised_outputs` on the `ContinuousBrick.SentenceReplay` ring (`_packed_replay`).
   - Respect `<retainBrickLtm>` (`self._drop_brick_ltm = not self.retain_brick_ltm`).
   - Pad short/tail batches with inactive lanes (`count = 0`, masked out of loss, credit, and LTM writes) to fixed batch width `B` so `NativeRuntime` incurs **0** shape-change rebuilds.
3. **Operator-mask cache invalidation:**
   - Include enabled operator availability (`enabled_tree_operators()` / `rule_available` / `tree_available` version or bitmask) in the compiled scan cache key in [MLXTraining.py](../../bin/MLXTraining.py) / [NativeScan.py](../../bin/NativeScan.py) so different student XML configs or stages never reuse a stale operator mask.

---

## 5. Always-On Buffered Round CSV

Update [DebugTrace.py](../../bin/DebugTrace.py), [SentenceAttends.py](../../bin/SentenceAttends.py), and [Models.py](../../bin/Models.py):

- Make round CSV logging **unconditional** (always-on, writing to `<run_dir>/rounds.csv` or the `<debugRoundCsv>` override path; never disabled by omitting the XML tag).
- Keep the CSV schema: `sentence,lane,step,operator,push,motor,rule,tree,reverse,done`.
- **Zero-overhead compile/MLX constraint:** In `Attends.end()` / brick completion, keep `torch.compiler.is_compiling()` and `get_proxy_mode() is not None` guards so nothing executes inside FX/MLX tracing or inside the per-round scan. Drain the completed `[T, B]` action tensor **once at the inter-sentence / brick boundary** into the buffered CSV writer so `make speed_gate` stays `>= 290.98 w/s` with `0` warm rebuilds.

---

## 6. `output/school/` Layout & `Assessment` API

```text
output/school/
  <student-type>/
    config.xml          # Student XML (trust, napping, retainBrickLtm, rulesAvailable, batchSize, sentencesPerBrick)
    report.json         # Stage history, scores, operator counts from rounds.csv, checkpoint manifest
    stages/
      <stage>/
        train.xml       # Generated by Assessment (trust="1.0", disjoint from test.xml)
        test.xml        # Generated by Assessment (trust="1.0", <conversation> episode boundaries)
        rounds.csv      # Always-on round operator log produced during qualification
        checkpoint.ckpt # Stage checkpoint (recreatable, gitignored)
```

Ensure `output/school/` is gitignored (covered by `output/` or added explicitly to `.gitignore`).

### `Assessment` Entry Points
- `emit_stage_xml(stage, out_dir, *, seed=...)`: generates strictly disjoint `train.xml` and `test.xml` in WikiOracle XML format (`trust="1.0"`, `<conversation>` boundaries, multimodal text + optional `32×32×1` scene payloads).
- `qualify_checkpoint(config_xml, checkpoint, test_xml)`: loads the checkpoint in eval mode, runs `test.xml` as a conversation, and scores strictly from output text + the always-on `rounds.csv` operator counts (zero internal model peeking).

### `Makefile` Integration
- Update `age_gate` in [Makefile](../../Makefile):
  - `AGE_GATE_EPOCHS ?= 6`
  - `AGE_GATE_BATCH_SIZE ?= 48`
  - `AGE_GATE_COMPILE ?= mlx-native`
  - `AGE_GATE_PYTHONPATH ?= /private/tmp/arbor-mx:bin`
  - Keep `AGE_GATE_COMPILE=none` working for CPU-only CI/dev.
  - Do **not** hardcode `--min-age` and do **not** clamp `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1` on `age_gate`.

---

## 7. Verification & Acceptance Criteria

### Unit Tests (`test/test_decoupled_school.py`)
1. **XML train/test generation & disjointness:** `emit_stage_xml` writes valid multimodal `train.xml` and `test.xml` with `trust="1.0"`, `<conversation>` boundaries, and zero train/test overlap.
2. **`nap()` O(1) online consolidation:** `model.nap(row_start=...)` consolidates only newly added rows, never replays `0 .. row_start`, never calls `Forgetting.sleep_pass`, and matches `<napping>true</napping>` config behavior.
3. **Always-on buffered round CSV:** CSV is written unconditionally at inter-sentence / brick boundaries without breaking `torch.compile` / proxy tracing; `qualify_checkpoint` checks operator usage strictly from the CSV + outputs.
4. **Sentence-ring supervised XML & inactive-lane padding parity:** `runEpoch` on `train.xml` with `retainBrickLtm=true` stages `_packed_replay` cleanly through `MLXTraining.run` (`ReferenceScan` / `scan-cpu`), retains LTM, and matches eager parity with inactive-lane padding (`count=0`).
5. **`output/school/` lifecycle:** `Teacher` creates, trains, saves, and qualifies a student inside a temp `school` dir without mutating model internals.

### CPU Regression Commands (Codex)
```bash
cd WikiOracle/basicmodel && BASICMODEL_DEVICE=cpu .venv/bin/python3 -m pytest \
  test/test_decoupled_school.py \
  test/test_visualize_blackbox.py \
  test/test_teacher_gate.py \
  test/test_mental_age.py \
  test/test_stage2b_memory.py \
  test/test_memory_cache.py \
  test/test_continuous_brick.py \
  test/test_doc_links.py -q
```
```bash
cd WikiOracle/basicmodel && BASICMODEL_DEVICE=cpu PYTHONPATH=bin:test .venv/bin/python3 test/check_ring_parity.py --engine scan-cpu
```

### Live GPU Acceptance (Antigravity, after Codex pushes branch)
- `make age_gate` on MPS with `MODEL_COMPILE=mlx-native`, `B=48 S=4`: certifies model age cleanly from `output/school/` with no intrusive `Teacher` hooks.
- `make speed_gate` on MPS with `MODEL_COMPILE=mlx-native`, `B=48 S=4`, `--four-cortices`: **`STEADY >= 290.98 w/s`**, `0` program rebuilds, `0` MLX rebuilds.

### Standing Rules
- No `xfail`, no `skip`, no fixed-seed shortcuts, no architectural bypasses, zero new `_concept_row_of(` calls outside `CONCEPTUAL`, and never touch/stage untracked `.claude/` or `* 2.*` files.
- Report any pre-existing unrelated failure (such as `test_stage2b_memory.py::test_stm_flat_view_and_export_m0_order`) explicitly instead of hiding or skipping it.
