# Tentative proposal to retire backpropagation and the Optimizer

**Item 1.0 research proposal, 2026-12-17. Decision pending.** This follows
[one Sigma/Pi architecture](2026-12-17-unified-sigma-pi.md) and
[single-pump cognition](2026-12-16-single-pump-cognition.md). Keep the
current training path, checkpoints and XML defaults until the alternative
both learns successfully and delivers a reproducible end-to-end speedup.
Neither outcome has been demonstrated.

## Hypothesis

Each stage can learn from its own input, output and a target supplied by
an observation or a neighboring stage. Attention can learn the long-term
cost of an operator from the next decision state. Together these rules
might replace the global derivative tape and the retrospective credit
sweep during waking cognition. The test is whether repeated local updates
carry enough information to learn delayed consequences, retain previous
skills and reduce the time required to learn.

Three operations must remain distinct.

| Operation | Information used | Purpose |
|---|---|---|
| Imagine | A stage's maintained inverse and current activation | Predict the preceding representation in the same pump |
| Local learning | Matched observation, prediction, target and activity | Change a stage's representation or mapping |
| One-step Bellman backup | Previous choice, observed cost and current legal action costs | Teach Attention the future cost of its choice |

A Bellman backup needs no inverse of the cognitive operator. An
irreversible action still produces an observed transition. A backward
graph traversal for imagination remains part of cognition.

## What must change

In the current [training step](../../bin/Models.py), the optimizer owns
parameters and [gradient projection](../../bin/GradientProjection.py)
combines reconstruction and answer gradients. Even when a local cut
blocks upstream derivatives, [the inverse bridge](../../bin/InverseLearning.py)
collects its output error in `_LocalBridge.backward` and reads
`_inverse_receipt.grad` at commit. Removing Adam alone would silently
remove that teaching signal. Likewise, [Viterbi credit](../../bin/ViterbiCredit.py)
can detach the return while policy and critic losses still require
differentiation. Turning off gradients is a test of the replacement,
not a way to implement it.

As a starting inventory, the ArborStudio S=1 B=8 sparse pump report
listed five conventional gradient recipients. They were the what codebook,
where entries, when entries, and Attention's idle head and bias. The
default run instead listed the two look request biases alongside the
three perceptual tensors. This inventory is workload dependent. It
excludes the activation receipts above and does not cover all models.

## A local teaching rule for Sigma and Pi

Use the shared factor, polarity, support, held-column and rank rules in
the [unified spec](2026-12-17-unified-sigma-pi.md). Each stage saves
only what it needs for the matched encounter. Work in Sigma's linear
chart or Pi's log chart. Preserve mandatory zero factors and absent
observations separately. Never take a log of an unguarded zero.

Let x be the actual input, y the stage output, t the desired output,
and G the reverse map for the **same weight version**. The proposed
target for the neighboring input stage is

```text
Δy = t − y
x_target = x + G(t) − G(y)
```

The difference removes the inverse's reconstruction offset. Where a
downward expectation is already available, pair it with the actual
upward observation. Use the matched ascent and descent to form the
local records. No additional full graph traversal is budgeted. An
outcome arriving after descent teaches its local boundary when available.
Moving it further on a subsequent encounter requires a matching state
or a learned prediction. Never attach it to an unrelated next sentence.

For a linear map W with maintained inverse M, the net correction in the
linear chart is M Δy. Reapplying W leaves (I − WM) Δy. For an exact
truncated SVD this is the residual orthogonal to the retained output
subspace. This statement concerns net corrections on fixed support.
It gives no general guarantee for separate poles, clipped nonlinear
activations, changing supports, or several simultaneously adapting layers.

**First experiment.** Use a normalized local outer product for a targeted
row. For one real-valued chart sample, the unconstrained reference is

```text
ΔW = η (t − y) xᵀ / (ε + xᵀx)
```

With y = Wx, the same sample's error scales by
1 − η ‖x‖² / (ε + ‖x‖²) before constraints. Use this as a unit test,
not a convergence claim. For paired evidence, accumulate errors separately
on each pole. A positive edge pairs like poles and a negative edge pairs
opposite poles. Update its magnitude using those matched products.
Use the shared support policy for edge admission and sign changes. Keep
signed correction statistics separate from nonnegative evidence.

Gather only admitted children, mask invalid samples, and accumulate
counts and products in fp32 on device. Use the unified Oja/Sanger frame
updates and Newton–Schulz retraction for representation learning. Give
each weight version one writer. Combine supervised corrections and
representation changes before publication, with explicit relative
strengths. Test these contributions separately. Reconstructing the
stage's own output without an independent target supplies no task error.

## One-step Bellman learning for Attention

The first experiment predicts **costs**. Lower is better. Give every
admissible action a comparable scalar Q(s,a) in the current cognitive
state. Retain the command identity, operand addresses and legal mask
needed to distinguish different uses of the same operator. A decision
that issues parallel actions must identify the legal joint command or
supply a tested decomposition of its cost. Independent minima over
incompatible menu entries are invalid.

For each observed transition use

```text
continuation = 0                                  if terminal
             = min Q(s_next, a) over legal a      otherwise
target       = immediate_cost + terminal_cost + γ continuation
δ            = target − Q(s, chosen)
```

Terminal cost is zero on ordinary transitions. Mask illegal choices
before the minimum. A nonterminal state with no legal choice must take
the defined failure or stop transition. Never multiply an infinite
masked minimum by zero. Charge an actual failure once. Padding, a
closed lane and an unissued command produce no learning sample.

Teach just the chosen output from the target and its saved local
features. For a tabular reference, write Q ← Q + αδ. For a Sigma/Pi
readout, use δ as the local output correction with the learning rate
applied once. Keep the next-state estimate fixed while forming this
sample. There is no derivative through the minimum, action selection,
operator, next state or earlier pumps. Preserve exploration among legal
actions and record action coverage. Test whether value learning can
replace the current score-function, critic, entropy and idle losses.
Do not simply reinterpret existing logits as calibrated costs.

For bounded costs and γ below one, the exact Bellman optimality map
contracts in the maximum norm. For a finite acyclic derivation γ may
equal one with an explicit terminal boundary. Include remaining budget
in the state when it affects transitions. Neither statement guarantees
convergence with shared nonlinear predictors, partial observations,
changing policies or changing representations. One-step learning can
take multiple encounters to carry a terminal cost back to the first
decision. Compare that delay with full-trace and tree credit.

## Pump timing and state lifetime

Keep one pending decision per live lane on the device. It holds the
episode identity, chosen command, predicted cost, immediate cost and
the local chooser features needed to teach that choice. It must survive
STM slot reuse without retaining a mutable pointer or a graph of past
activations. Count its bytes. No tape proportional to the number of
rounds is permitted for learning. The grammatical tree, output canvas
and evidence needed by the task still have their own lifetimes.

1. Ascend once. Compute legal action costs for the current state.
2. Settle the preceding nonterminal decision in this lane from those
   costs. Select and execute the current command. Save its local record.
3. Descend once. Read motor junctions, match predictions to observations
   and accumulate local corrections only for issued work.
4. On done or a task-defined terminal failure, settle the final record
   with zero continuation and the observed terminal cost. Close it
   exactly once before lane reuse. A scheduling interruption alone is
   not a terminal event. Preserve the pending record across a genuine
   continuation. Define and test the policy for time-limit truncations.
5. When the first target closes admission, let the remaining lanes
   drain independently. Never bootstrap across a sentence reset.
   If an answer arrives only at the break, retain a bounded final
   record keyed by lane and segment until that outcome arrives. Do not
   invent zero cost, overwrite the record or charge the next sentence.
   Measure this extra storage separately from the one-step state.

**Online credit and publication.** Compute each target as soon as its
successor or terminal outcome exists. Initially freeze weights within
the brick and accumulate proposals for one sound publication. This is
online assignment with delayed weight visibility. Compare it with a
device-local working copy updated after each transition if delayed
visibility hurts learning. A working copy needs versioned inverse views,
deterministic reduction of simultaneous writes and rollback. Include
its memory and refresh cost in the comparison.

## Retiring the Optimizer safely

Create a writer inventory for every training mode, including lazy
parameters, supervised answers, sensory and motor paths, grammar,
candidate rows, exploration and sleep. Each mutable tensor must have
one local rule, an explicit nonlearning role, or a documented blocker.
A parameter receiving no gradient in one run is insufficient evidence
for removal.

| Current responsibility | Proposed replacement |
|---|---|
| What codebook and place/time entries | Local assignment and reconstruction against observed events. Compare learned and fixed coordinates before choosing either. |
| Attention, value, idle and request heads | Direct cost or prediction targets. Retire a head only when its behavior is covered by its successor. |
| Motor, answer, grammar and expectation learning | Explicit local targets from witnessed output, reference and prediction errors. Preserve silence, timing and outcome ownership. |
| Conflicting objectives | Keep separate local proposals and counts. Compare a weighted combination with removing the opposing component at the shared row. Track both objectives for regressions. |
| Adam or SGD, scaling, clipping and regularization | Direct bounded updates with local rates, finite checks, support constraints, shrinkage and factor retraction. No optimizer moments or gradient scaler. |
| Parameter registration, checkpoint and reporting | Register local writers and versions at construction and adoption. Save factors, statistics, rates and episode state needed for exact resume. Report actual parameter changes. |

Replace [optimizer preflight](../../bin/Optimizer.py) with validation of
targets, proposals, factor conditioning and proposed state. Keep
[BreakPacket](../../bin/BreakPacket.py) as the single transfer. Gate
durable learning, memory, candidate promotion, version increments and
cursor publication on a sound packet. A rejected brick must leave no
partial learning or stale statistics. Preserve the existing model when
importing an old checkpoint and explicitly report any discarded optimizer
state. Test resumed behavior against uninterrupted local training.

## Experiments and decision

Use the unified Sigma/Pi implementation with conventional training as
the control. If that baseline is unavailable, report prototype findings
separately. Keep the same data order, model capacity, legal actions,
precision and evaluation workload. Change one mechanism at a time.

1. Replace derivative-based local receipts while retaining the existing
   trajectory targets. Check one-stage corrections, zero activity,
   disputed evidence, rank loss and target identity under replay.
2. Compare one-step and retrospective credit with the same local writers.
   Use a deterministic four-decision chain with unit terminal cost,
   zero initial predictions, γ = α = 1 and one publication per encounter.
   The first decision should receive cost one on encounter four.
   Add branching alternatives, irreversible transitions, delayed answers,
   invalid actions, mixed lengths, cutoff and rollover isolation.
3. Replace remaining conventional writers. Run the entire learning
   lifecycle with autograd disabled and without constructing an optimizer.
   Instrument backward calls, saved tensors, gradient access, optimizer
   construction and steps, including admission and sleep. Verify that
   expected weights really change and that a failed packet changes none.
4. Compare held-out reconstruction, answer accuracy, legal completion,
   cutoff rate, operator count, retention and time to the same competence.
   Include long dependencies and previously learned skills. Predeclare
   quality criteria and repeat across independent runs. Keep all existing
   test tolerances. A faster learner that stops early or forgets fails.
5. On ArborStudio MPS bf16 compare B=8 at S=1, 4 and 10, with equal
   packing capacity in each pair. Report repeated steady wall times,
   completed sentences/s, words/s, active and scheduled rounds, update
   and consolidation time, driver peak, and time to matched quality.
   Include setup, delayed terminal handling and any additional replay.
   Separate eager and Inductor results. Require 0 / 1 / 0 native reads,
   no steady recompiles and driver peak below 10.66 GiB. Keep the
   [solver audit](2026-12-17-unified-sigma-pi.md#delivery-order-and-exit-gates).

Record results in [Testing](../Testing.md). **Retirement requires both
quality and speed evidence.** Demonstrate a repeatable throughput gain
beyond run-to-run variation and faster time to matched learning quality.
Report progress against the separate Item 1.0 target of 10 sentences/s.
If a gate fails, retain the reference path and identify the failing
mechanism. A retrospective sleep experiment is optional and must account
for its full cost. This proposal does not authorize deleting the existing
trainer or changing production defaults.
