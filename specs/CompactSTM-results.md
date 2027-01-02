# Compact STM verification

## Two-input attention follow-up

The [compact attention interface](../doc/Attention.md#compact-attention)
matched sequential ticks exactly on the two-brick CPU scan with learning
audit. Both graph input modes passed the interface, slot permutation and
blocked-memory checks.

With full graph input, the CPU `previous_word` diagnostic trained on 48
trials (144 sentences, B=48, automatic storage, dual clocks). The frozen
checkpoint scored **16/96** and collapsed. The operator counts were 1,296
`activate` and 144 `idle`. The previous root reaches attention in the live
test, but this run does not establish learned one-back use. It also does
not isolate the effect of compression.

## Original compact STM baseline

The following measurements describe `d6e7c7620` before the attention change.

Branch `codex/compact-stm` starts at `2009dff17d`. Use
`BASICMODEL_STM=compact` for these runs. The paired ring remains the
default during evaluation. See the [inventory](CompactSTM-inventory.md)
and [storage semantics](../doc/STM.md#compact-comparison).

## Storage

[CPU allocation probe](../test/compact_memory.py), independent macOS
process per vocabulary, B=48, D=64, one transient head, N=32. All figures
are bytes. The graph uses bf16. The forest includes fp32 points and
poles plus int64 structural metadata, addresses and clock stamps.

| V | Eight paired fields alone | Live graph | Forest | Combined payload | Process peak RSS |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 10,000 | 15,360,000 | 1,920,000 | 3,614,784 | 5,534,784 | 210,550,784 |
| 100,000 | 153,600,000 | 19,200,000 | 3,614,784 | 22,814,784 | 227,557,376 |
| 1,000,000 | 1,536,000,000 | 192,000,000 | 3,614,784 | 195,614,784 | 400,261,120 |

Peak RSS includes the interpreter and Torch. The probe allocates the
representation alone. Training also holds weights, graph propagation
buffers (including current and previous unit-delay views), percepts,
learning state and temporary projections. It does not measure training
at a million vertices. N=16 overflowed during corpus warm-up. N=32
completed those ten warm-up bricks.

## Blind word diagnostics

Each CPU student trained on 48 trials and 144 sentences, automatic
storage, dual clocks, B=48. One frozen checkpoint per task was reloaded
for each control. Both menus included recall. The one-back exam scores
two responses in each of 48 three-turn trials, including
`bat · bag → bat · cub → bag`. The degraded exam scores the last response
after two words with different stems. The single-cue variant removes
the distractor, preserving all eight targets six times each, including
`bat · ba → bat` and `bag · ba → bag`.

| Exam | Trials / sentences | Natural | Block STM activation | Block recall | Disable decay |
| --- | ---: | ---: | ---: | ---: | ---: |
| One-back | 48 / 144 | 16/96 | 14/96 | 16/96 | 16/96 |
| Partial with distractor | 48 / 144 | 6/48 | 6/48 | 6/48 | 6/48 |
| Partial alone | 48 / 96 | 6/48 | 6/48 | 6/48 | 6/48 |

All conditions triggered the collapse check. The students exercised
look and activate. Neither chose recall. Blocking activation prevented
its memory read while leaving operator selection observable. On one-back,
the natural read returned cup 48 times, fat 24 times, bat 12 times and
fan 12 times. With STM blocked it returned fat 86 times and bat 10 times.
The partial-cue student answered fan on every distractor trial. The
one-back difference comes from one checkpoint. These results do not
establish reliable one-back learning or a benefit from decay. These exams do not advance the certified age.

Run each stage with a fresh output and corpus directory, then run the
[matched replay](../test/compact_controls.py) on its report.

```sh
export BASICMODEL_DEVICE=cpu BASICMODEL_STM=compact BASIC_AUTOLOAD=0 PYTHONPATH=bin:test
for stage in previous_word degraded_word
do
    dir="output/compact/$stage"
    .venv/bin/python bin/Teacher.py --school --gate --model data/MM_early.xml \
        --epochs 1 --batch-size 48 --patience 0 --stage "$stage" --trace-events \
        --storage automatic --dual-clock --corpus "$dir-data" --output "$dir"
    .venv/bin/python test/compact_controls.py "$dir/default/report.json" "$dir-controls"
done
```

## CPU and native checks

```sh
export BASICMODEL_DEVICE=cpu BASICMODEL_STM=compact BASIC_AUTOLOAD=0 PYTHONPATH=bin:test
.venv/bin/python -m pytest test/test_compact_stm.py test/test_biological_clocks.py \
    test/test_affective_transfer.py test/test_animus_conditioning.py \
    test/test_four_cortices.py test/test_paired_temporal.py test/test_doc_links.py
.venv/bin/python test/check_ring_parity.py --engine scan-cpu --batch-size 2 \
    --depth 2 --bricks 2 --rounds 32 --audit-learning --out output/compact/parity
```

On ArborStudio run `PYTHONPATH=bin .venv/bin/python test/compact_native.py`.
The integer stack kernel and Torch agreed exactly across 18 layouts.
The test includes repeated occurrences, pending siblings and clipped
walks whose overflow must remain visible to the caller.

The set operations use max for union, min for intersection, the relative
complement a(1−b), geometric mean for overlap and b weighted by the
degree of inclusion of a in b for part. Fuzzy inclusion is one minus
the largest positive coordinate excess of a over b. Unit tests cover all
five functions. The supplied-operator integration probe covers union and
intersection through the next order-zero ascent.

The final CPU runs passed 282 distinct tests. The six requested suites
account for 267 and the compact suite adds 15. The allocation audit
checks intermediate tensor sizes on a compact open, write, rollover and
read, and the live model test checks the graph delay depth. The CPU
reference scan matched sequential ticks exactly for two bricks with
learning audited. The paired comparison also matched two bricks.
An intermediate resume check rejected a compatible five-array archive
before its first phrase. Resume now distinguishes the paired sixth
closing field from the shared five-array archive. The original checkpoint
test passed on rerun.

## ArborStudio

MPS, bf16, mlx-native. Run each gate from a fresh checkout of the
implementation with its own output paths.

```sh
export BASICMODEL_STM=compact BASICMODEL_DEVICE=mps MODEL_AMP=bf16
make speed_gate
make age_gate AGE_GATE_ARGS="--output output/compact/agefinal --corpus output/compact/age-datafinal --dual-clock"
```

The unfused N=32 comparison measured 258.00 words/s with zero graphs
and zero warm rebuilds. The native implementation moves the bounded
integer prefix walk into a single MLX kernel. Point and evidence gathers
remain in the shared graph.

The first isolated timed native pass reached **270.02 words/s** on 8,859 words
in 32.809 s, zero warm program or MLX rebuilds and zero graphs. It missed
the 300 words/s threshold. The ten timed bricks completed 1,920 sentences.
At active inventory 8,146 the highest MLX peak across the timed bricks
was 4,882.63 MiB.

The fresh age run reached **0.54**. Both menus exercised look, activate
and done. Training counts include rehearsal.

| Stage | Training trials | Training sentences | Exact | Class accuracy | Collapse |
| --- | ---: | ---: | ---: | --- | --- |
| s1_activate | 96 | 380 | 48/48 | Felix, cat, self 100% each | No |
| s1_conceptualize | 192 | 572 | 8/48 | Ciao 100%, dog, mat, silence 0% | Yes |
| s1_activate retention after failed stage | 0 | 0 | 16/48 | self 100%, cat and Felix 0% | No |

The second checkpoint answered Ciao 48 times. The original activation
checkpoint remains certified. Activation was exercised 782 times on both
activation exams and 368 times on the second-stage exam. The existing
assessment excludes graph execution methods from the operator menu and
requires conceptualize for this stage. Its operator check reports that
method missing. Even independent of this check the second checkpoint
fails accuracy, collapse and retention. No criterion was changed.

The final shared descent passed **303.93 words/s** over 8,859 steady
words in 29.148 seconds, zero warm program or MLX rebuilds and zero
graphs. All ten measured bricks completed 9,852 words and 1,920
sentences. MLX peak was 4,166.53 MiB.
Both operands now descend beside the other requests. Only the world
reading receives prediction credit. The two-brick CPU parity run and
265 tests passed again after this change. The 17 conditioning tests,
word diagnostics and age gate ran before this final optimization.
Their menus do not enable the five set operations.
