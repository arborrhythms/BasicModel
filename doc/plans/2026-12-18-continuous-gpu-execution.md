# Continuous GPU Execution and Compiler Handcuff Removal

Status: **Planned** (target: Codex, branching off the integrated `main` after
`claude/post-integration-tier1` + `codex/bind-credit-grammar-regions` + 2-place
`.where`). Builds on the deferred outline in
[FutureWork](../FutureWork.md#continuous-gpu-brick-loop-with-streaming-input)
and the earlier commits on `origin/codex/incremental-candidate-frames`
(`7684d8938f`, branched from `207d93bbae`).

## Goal

Eliminate legacy two-pass autograd compiler restrictions under
`training.noBackprop=true`, integrate the incremental Sigma/Pi frames and queued
`BreakPacket` overlap from `codex/incremental-candidate-frames`, measure the
real inter-brick host gap vs intra-brick GPU utilization on ArborStudio
`MPS bf16` Inductor, and then move brick-to-brick control onto a bounded,
device-resident ring loop without sacrificing per-stream transaction safety.

## Stage 0 — Rebase and Integrate `codex/incremental-candidate-frames`

Branch from the pushed `main` tip (not directly on `7684d8938f`, which is 36+
commits behind `main`). Port:

- `3c156f7342` / `94fe1417aa` — incremental Sigma/Pi candidate frames (normalized
  random mode insertion, stabilized null directions, direct frame
  checkpointing, post-initialization decomposition audit).
- `74a16d4e98` — queued device `BreakPacket` transfer overlap with sentence
  cleanup (`bin/BreakPacket.py`, `test/brick_transfers.cpp`).

Resolve the two code conflicts (`bin/SigmaPiOperator.py`, `bin/SparseGraph.py`)
cleanly alongside:

- Option 2 `columnNormalizedSigmaPi` and closed-root `inverseChainWeight`,
- `OperatorCritic` (`--sigma-pi-cost-critic`) and `IdentityCredit`
  (`--bind-target-critic`),
- Native 2-place `.where` (`POINT_WIRES = 12`, `WHERE_WIRES = 24`).

Preserve `torch.autocast(..., enabled=False)` around every fp32/fp64 local-learning
matmul.

## Stage 1 — Lift Legacy Autograd Compiler Handcuffs (`noBackprop=true`)

These restrictions were added for two-pass autograd backward graphs and hold
Inductor back under `noBackprop=true`:

1. **MPS default backend (`bin/util.py:545-559`):**
   Default MPS compile backend to `"inductor"` when `training.noBackprop` is
   enabled (retain the `"eager"` fallback only for legacy autograd configs that
   hit the upstream multi-dim reduction `r0_0` backward codegen bug).
2. **AOTAutograd/Metal fusion caps (`bin/Models.py:8579-8591`):**
   Under `noBackprop=true`, stop forcing `_aot_config.donated_buffer = False`
   and skip `retained_backward_compiler`. Sweep `BASICMODEL_MPS_IOBUF` and
   `BASICMODEL_MPS_REALIZE` upward (e.g., `24/28` within Metal's 31-buffer
   kernel-argument limit) and record exact compile time, steady throughput, and
   driver peak.
3. **Remove unnecessary native MPS exclusions (`bin/Models.py:8602+`, `bin/Salience.py`):**
   Remove `Salience`'s `cond_branch = full and compiling` (`torch.cond`)
   host-sync lowering under `noBackprop=true` so `SentenceAttends.narrow`,
   `FieldReverse._reverse_core`, and `ChunkJournal._apply_core` can compile
   through Inductor on MPS with zero steady graph breaks.
4. **Compile hot single-pump no-grad kernels:**
   Bring `OperatorCritic.forward`, `GraphPump.*`, `Salience.*`,
   `SparseGraph.Sigma.*`, and `IdentityCredit.*` into Inductor-compiled regions
   with static shapes and zero steady recompiles (`graphs == 0` on Brick 1+).

## Stage 2 — Measure Inter-Brick Gap, Then Device-Resident Multi-Brick Loop

Before adding persistent loop complexity, measure on ArborStudio `MPS bf16`
(`B=8 S=1` and `B=16 S=4`, Inductor `max-autotune`, `--no-backprop
--sigma-pi-cost-critic`):

- **Intra-brick GPU utilization** and **inter-brick gap** (last GPU kernel of
  Brick *k* to first GPU kernel of Brick *k+1*), attributing input staging,
  allocation, host sync, and Python dispatch separately.

Then implement the device-resident loop from `a1c3228b57`:

1. **Bounded per-lane device input rings:** bytes, sequence numbers, and
   document boundaries stay on device. Keep unread input, partial units, cursor
   advancement, resets, and the active sentence window resident. Pause starved
   lanes without generating synthetic commands; never overwrite unread input.
2. **Device-side commit barrier:** commit validated updates, memory identities,
   and percept addresses on device while preserving per-stream transaction
   checks and the shared weight-update barrier. A rejected brick must block
   dependent work and retain its diagnostic until acknowledged. Keep ordinary
   telemetry decoupled from commit.
3. **Bounded multi-brick loop:** carry state across multiple bricks in one
   submission with output backpressure, clean stop, checkpoint, and restart at a
   committed boundary. Measure submission time separately from device-to-host
   reads.

### Required Correctness Tests

- Two preloaded bricks in one submission with unequal lane lengths and zero host
  decisions between them — verify bit-for-bit (or exact-tolerance) parity in
  consumed bytes, emitted strokes, memory state, and learned parameters against
  two ordinary sequential bricks.
- Fault injection: invalidate the first brick and verify the second brick cannot
  consume rejected state and surfaces the diagnostic.
- Continuous refill, ring wraparound, slow consumer backpressure, and restart
  from a committed boundary.
- No `manual_seed(`, no `@pytest.mark.skip`/`xfail`, zero new `nn.Linear` on
  active paths, zero new `_concept_row_of(` outside `CONCEPTUAL`.

## Acceptance Gates (ArborStudio `MPS bf16`, Strictly Sequential)

- ATen census + solve audit (`B=8 S=1`, `B=16 S=4`): `0/1/0` reads (or `0/0/0`
  between consecutive bricks inside one submission), `0/0/0` solves, `0` steady
  graphs on Brick 1+, driver peak `< 10.66 GiB`.
- Matched `bench_tree_pump.py` (`B=8 S=1` and `B=16 S=4`, Inductor
  `max-autotune`, `--sparse-graph --no-backprop --sigma-pi-cost-critic`): report
  steady `sent/s`, `words/s`, `input_reconstruction`, driver peak, and
  inter-brick gap vs the pre-round `main` baseline.
- `3×` fresh `age_gate` (`AGE_GATE_ARGS="--no-backprop --sigma-pi-cost-critic"`):
  reload `age 1.00`, `one word 8/8`, `form 8/8`, `echo 19/19`, `Felix >= 10/11`,
  wall `<= 109s`.
- Update `doc/Testing.md` and `todo.md`; keep `test_doc_links.py` and
  `test_document_covers.py` green.
