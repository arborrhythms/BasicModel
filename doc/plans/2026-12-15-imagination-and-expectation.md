# Conceptual expectation, attention and imagination

**Proposed architecture for Items 1.0 and 1.1, 2026-12-15.** The
[accumulator](../../bin/SensoryField.py) and its [tests](../../test/test_sensory_field.py)
implement an earlier write rule in isolation, which blends the sources as
it stores them. They must change to the rule of
[section 4](#4-sensory-accumulation-and-blink). [Attention](../Attention.md)
and [Expectation retention](../ExpectationRetention.md) describe the existing
reader. This proposal changes the order of decisions and the interpretation
of expectation. It does not enable a new training objective.

## 1. Decision

**Cognition makes implications available in conceptual space. Attention
uses them to choose operations. Imagination gives selected concepts a sensory expression
when one is useful.** Attention must be able to choose an operation without
first projecting the whole conceptual field into percepts.

Consider a cube with three visible faces. The visible faces support the
concept of a cube. Its other faces are implicit in that conception now.
Attention might choose to imagine a hidden face, examine the relationship
between faces, turn the cube, or describe it. Only a choice requiring sensory
expression needs to visualize that face. The model can understand that
the cube has six faces without first drawing six faces.

## 2. The revised architecture

**Four networks share the work.** Cognition is the bidirectional graph.
The other three networks read a shared encoding of the current state,
including the conceptual implications available after opening.

| Network | Responsibility |
|---|---|
| Cognition | `cognize()` builds the conceptual field from percepts. Its present implications constitute conceptual expectation. `imagine()` projects relevant concepts through the same graph into sensory space on demand. |
| Attention ([AttentionNetwork](../../bin/AttentionNetwork.py)) | Choose operations for the next tick and write its own working memory into proprioception. |
| Sensation ([LookNetwork](../../bin/LookNetwork.py)) | When `look()` runs, form the entire conceptual request and use it to determine what to examine, where and when. Read the external evidence there. |
| Action ([MotorNetwork](../../bin/MotorCortex.py)) | When `act()` runs, determine what to express and where to place the stroke. |

Keep the [separation of choice, request and stroke](2026-12-10-attention-look-act.md).
Each has its own hidden layers. Neither Sensation nor Action consumes
Attention's hidden vector. In four-way execution, both read the working
memory Attention committed on the previous tick. This supersedes the same-round
reading of that plan (its ruling 10 and acceptance items 6 and 12), because
pipelining is necessary (Alec, 2026-12-15). The serial mode and the existing
`pipelinedRounds` mode keep the same-round contract and its tests until they
are retired. Four-way execution needs its own tests
that a value written on one tick is read by all three networks on the next,
and that a loss on a look's request reaches the write head through it.
Shared inputs and working memory can still carry gradients. Keep the
request head entirely in Sensation.

```text
             Committed state and pending commands
          ┌────────────┬────────────┬────────────┐
          ▼            ▼            ▼            ▼
      Cognition    Attention    Sensation      Action
      concepts     commands     percepts       strokes
      and images   and memory   and receipts   and canvas
          │            │            │            │
          └────────────┴────────────┴────────────┘
                             ▼
                Commit for the next tick
```

**The target is four-way pipeline parallelism.** Attention prepares the
next commands while Cognition, Sensation and Action execute previously
committed commands. All four read the same immutable snapshot.
The opening observation has its own independent path. A later look can
use a committed image. No cycle must finish in one tick. Expectation
requires no fifth network in this design.

### What the field contains

| Distinction | Meaning | Constraint |
|---|---|---|
| Observed | Activity supported by the current external reading | Keep its source and coverage available for reconstruction. |
| Implied | Activity supported by learned relations, spreading activation or relevant remembered context | It can guide choice without counting as a new observation. |
| Attended | The part selected for the current operation | Selection confers relevance. It adds no evidential support. |

These are distinctions within one cognitive graph. A concept can have
both observed and implied support. Selection is independent of either.
Preserve source information separately from the For and Against lanes.
An inferred Against is just as possible as an observed Against.

Start with a view of the active conceptual field, including its supported
implications. Do not allocate a second full conceptual inventory or train
a second network merely to duplicate it. The implementation must show
which implied activity reaches the chooser. If existing activations conflate
sources, preserve a source mask or separate contributions at the read
boundary before using them for credit.

### What Attention reads and selects

Expose the conceptual expectation **before** menu scoring through the
shared encoding. Preserve order, both evidence lanes, STM structure,
goals, proprioception and whether sensory or motor work is pending.
Use the existing attention view that excludes the raw opening residual.
Verify that the encoding distinguishes hypotheses with different relevant
parts. Add a selective conceptual read if pooled summaries lose that
distinction. A summary that merely reports total activation is insufficient.

Attention chooses an operation. The operation reads its operands from
committed state. Choosing `look()` leaves the request to Sensation.
Keep the search goal distinct from belief about the content. Looking for a cat in a room thought empty is a valid choice.
Changing the search goal can change the request without inserting a cat
into the expected field.

For `imagine()`, pass the operand’s two-lane conceptual activity
to the existing downward graph. Use the result before any intersection
with external occurrences as the expected perceptual field. A look
independently reads what is available at its selected place and time.
Its activity remains bounded by the occurrence's own activity. Share an
inverse result only when operands, support, chart, delay, routes and
gradient ownership agree. A common graph alone does not establish that
two calls have the same result.

## 3. Kinds of attention

Chapter 16 of [The Whole Part](../background/theWholePart.epub) distinguishes
stimulus-driven and goal-directed attention. Both operate here. Strong,
unexpected or emotionally significant evidence can draw attention from
below. A goal can restrict the conceptual wholes under consideration from
above. Conceptual expectation informs the choice without making the model
blind to unfamiliar evidence.

The scope of attention can change in two ways. **Mereological attention**
selects a whole or some of its parts. **Referential attention** selects
the level at which something is considered, such as a spoken word, its
occurrence as a thought, or what it refers to. These distinctions cross
the following four kinds of operation scheduled by Attention. Conceptual and
structural operations both run in Cognition.

| Responsibility | Choices | What makes the choice useful |
|---|---|---|
| Sensation | `look()`, `blink()`, idle | A relevant detail, missing evidence, distraction or a need to examine afresh |
| Conceptual | `apply()`, `cognize()`, `extend()`, `intend()`, `imagine()` | An available implication, relation or operand |
| Structural | `enqueue()`, grammar operations, `dequeue()`, `remember()` | Pending material, tree structure, completeness and capacity |
| Action | `act()`, idle, completion | What can be expressed from committed cognition and the remaining canvas |

Keep the shared encoder and initially share the concept stage between
conceptual and structural choices. Recognition, confirmation, surprise
and curiosity are possible reasons for a choice. Do not prescribe operator
sequences or require a separate policy for each reason. In particular,
neither confirmation nor the reduction of surprise is the governing reward.

## 4. Sensory accumulation and blink

Keep raw external evidence, the selected imagined contribution and the
accumulated sensory field distinguishable. The first is the authority for
observation, reconstruction targets, admission and assessment. The second
can include a voluntary counterfactual. The third is a working field for
perception and further thought. Blending cannot turn imagination into
external testimony. Derive the blend when it is read and never store it in
place of its sources. Do not apply a second expectation gain to a contribution
already blended into this field.

For each batch lane and stable sensory address, retain two records, one
observed and one imagined. Each holds an integer write count and an fp32
mean with separate For and Against values. Align writes
by percept identity and relevant spatial and temporal extent. A position in
a ranked list is not a stable address. Clear the count when ownership
changes. Resolve duplicate references to the same occurrence within a
source before committing a write.

*(Order-0 routing ruling — Alec, 2026-12-15:)* `imagine()` paints
`SensoryField.imagined` using **`w⁻ᵀ` lane-swapping** at all orders (including
Order 0), preserving top-down *apoha* so imagining a concept marks its
opposing features as expected-absent (`[0, 1]`) for surprise comparison
against `observed`. By contrast, `look()` stamps `.state` on observed
percepts using **same-lane routing** at Order 0 (while keeping `w⁻ᵀ`
lane-swapping at Order >= 1 in `Salience.above`), so wide `[1, 1]` attention
comprehends co-present objects together and focused `[1, 0]` / `[0, 1]` looks
do not cross-leak or block requested evidence.

1. Apply `blink()` to the selected lanes, clearing the means and counts of
   both records. A blink invalidates stale sensory results. It preserves STM,
   the pending word receipt, delayed cognition, attention memory and the
   motor canvas. Sentence `reset()` retains its broader responsibilities.
2. For each addressed cell, update only the record of the source that wrote.
   Add the incoming value to that record's mean multiplied by its count,
   divide by the new count, and store both. A write of zero counts. An
   unexamined address retains its value and count.
3. Commit both lanes and both records together. A simultaneous look and
   imagination write to different records, so neither displaces the other.

### The filter between imagination and perception

Imagination and observation should not directly contradict each other, yet
we sometimes see things in clouds, and that reading must be preserved. Our
perception of reality contains at least some trace of our imagination
(Alec, 2026-12-15). Treat the boundary as a semi-permeable filter. It is
nearly closed in ordinary waking perception, where imagination works below
notice. It opens wider in hallucination or under drugs.

Let $O$ be the observed mean, $n$ its count, $I$ the imagined mean and
$\pi$ the permeability, with $0 < \pi \le 1$. For each evidence lane, the
experienced value at an examined address is

$$
E = \frac{n\,O + \pi\,I}{n + \pi}.
$$

An address with no imagined write gives $E = O$. An address never examined
gives $E = \pi I$, a faint image marked as imagined.

- **Repetition gains nothing.** The imagined count does not appear in $E$.
  Imagining 0.8 once or nine times before one look at 0.2 gives the same
  0.255 at $\pi = 0.1$. After three looks it is 0.219. The former rule gave
  0.5 and 0.74 for one and nine imaginings before one look.
- **Clear evidence cannot be reversed.** Compare the two sources by For minus
  Against. Imagination can change the sign of the experienced value only
  where $n\,|O_{net}| < \pi\,|I_{net}|$.
- **Ambiguous evidence can be tipped.** Where For and Against nearly balance,
  a faint image decides the reading. This is the face in the cloud. Each
  further look narrows the opening.
- **The reading keeps its sources.** Seeing a face in a cloud leaves an
  observed cloud, an imagined face and an experience of both. Cognition can
  report the face while still reporting that it is looking at a cloud.

Proposals (Claude) for building this:

- Make $\pi$ one configured value per model, starting at 0.1 in waking.
  Zero is for ablation only, since some trace always remains. Do not learn
  it at first, because a loss could open the filter to make its own
  expectations come true.
- Let `cognize()` examine the imagined record at full strength when
  Attention chooses to. The filter governs what imagination adds to
  perception. It does not weaken deliberate thought about an image.
- Raise $\pi$ deliberately for the dreaming experiment and for a study of
  hallucination. Record its value with every result.
- Report how often imagination changes the sign of an experienced value, and
  how often a later look reverses it.

This is a deliberate exception to
[Expectation retention](../ExpectationRetention.md), under which expected
activation is never added to comprehension. Automatic expectation still
reaches perception only through attention. Only an image made by `imagine()`
passes this filter.

Keep a separate receipt for the pending unit, its percepts, its activity
and any part of the input read with it. An imagined reading cannot admit a word, mark it accepted,
satisfy an STM push, overwrite the receipt or reinforce LTM. This holds at
every permeability. Test repeated imagination followed by contrary evidence
for self-reinforcement. Keep the observed and imagined contributions
distinguishable through subsequent cognition even if the experienced values
are identical.

## 5. Pipeline parallelism

### Lagged cortex operations

Each tick starts with a committed snapshot. Attention can issue one
command per execution stage per lane, including idle. It sees pending
commands, occupied buffers, available destinations and outstanding work.
Its new commands and proprioceptive writes become visible at the next
tick. The other three networks can start without waiting for Attention.

| Network | Reads at the start of the tick | Available on the next tick |
|---|---|---|
| Cognition | Committed command, sensory field, pending receipt, STM, concepts and delay | Updated concepts and STM, optionally an imagined sensory contribution |
| Attention | Shared encoding, goals, working memory and stage readiness | Commands for Cognition, Sensation and Action, plus updated working memory |
| Sensation | Committed command, shared encoding, external occurrences and sensory history | External reading, coverage, place and pending receipt |
| Action | Committed command, shared encoding, confirmed pushes and cursor | Stroke, canvas and proprioceptive feedback |

A simultaneous look and imagination can contribute to the same sensory
commit, each to its own record. The look cannot use an image still being computed on that tick.
A stroke cannot claim a simultaneous push. Attention sees the new
conceptual field on its next decision. Advance the neural delay once
per tick. Do not add a second delay to an existing recurrent edge.

### Example of continuous operation

Assume three independent looks, one cognitive operation per response
and a ready motor canvas. Attention can schedule a consumer before its
input arrives when the operation is already known. The consumer checks
for the committed input at execution. Letters identify successive items.

| Tick | Cognition | Attention issues for next tick | Sensation | Action |
|---|---|---|---|---|
| 0 | Idle | Look A | Idle | Idle |
| 1 | Idle | Consume A, look B | Look A | Idle |
| 2 | Consume A | Consume B, look C, express A | Look B | Idle |
| 3 | Consume B | Consume C, express B | Look C | Express A |
| 4 | Consume C | Express C | Idle | Express B |
| 5 | Idle | Idle | Idle | Express C |

Three items take six ticks including command issue, fill and drain.
All four networks work on tick 3. If choosing the next look depends on
a conclusion being formed, Attention must wait until that conclusion
commits before issuing the look. Unrelated work can continue. Measure
hardware overlap separately because one accelerator may serialize kernels.

### Round contract

- The opening look reads the external bank independently of prior
  expectation. Count it once if admitted to the accumulator. Preserve
  the existing open-attention boundary.
- Reserve destinations per lane. At execution, check that the required
  operand is present and belongs to the expected episode and item.
  Hold a blocked command without overwriting it or issuing it twice, but
  only while its producer is still working (see [NOP](#when-a-command-cannot-run)).
  Allow independent stages to advance. Credit each outcome once to the
  decision that issued the command, including across stalls.
- Enqueue consumes the prior receipt. A simultaneous refill can replace it
  only when released. If no replacement is found, leave it empty and commit
  an explicit empty result for that item. A stalled
  consumer blocks replacement only in that lane. Initially make blink
  exclusive with look, allowing an independent new image after the clear.
- Readiness depends on operands and destinations. A previous committed
  field is legitimate input unless an operation explicitly requires a
  pending result. Replace the broad `field_busy` exclusion only after
  separating writes. Averaging sensory activity cannot resolve competing
  cognitive writes. Stage the look's evidence for the next tick.
- Record lane, episode and issuing tick for each command. Idle stages
  preserve state. Drain accepted work before normal completion. Early
  `done` cancels new work and carries the existing incomplete-answer cost.
  Rollover clears only ending lanes. Reject stale completions and detach
  the retired history without cutting gradients in continuing lanes.

### When a command cannot run

A command whose input can no longer arrive becomes a `NOP()`. Without this,
a look that finds nothing leaves its consumer holding Cognition's only place
in that lane, and normal completion cannot drain. `NOP()` is an outcome of
execution. Attention does not choose it, so it adds no operator to the menu
and moves no operator index. Idle remains the choice to do nothing.

Convert a held command to a `NOP()` in its own lane when:

- its producer commits an empty or failed result for the expected item;
- its episode or item has ended; or
- no stage in the lane can advance and no work is in flight, as when two
  commands wait on each other or a destination can never be released.

Otherwise keep holding it. A `NOP()` changes no sensory record, receipt, STM,
canvas or delay, and frees its stage for the next tick. A command that depends
on its result becomes a `NOP()` in turn. Record it with the issuing tick and
its reason, and show it to Attention through proprioception on the next
decision.

Proposal (Claude): a `NOP()` pays the ordinary round cost and earns no
credit for success. It pays no illegal-operator cost, because the command was
legal when issued. Report its rate, since a policy that schedules consumers
carelessly would otherwise look busy.

## 6. Relationship to reconstruction

Use the notation of chapters 6 and 7 of *The Whole Part*. Sensory space
is $N$, conceptual space is $C$, and $p$ denotes a sensation.
Conceptualization is the whole function and visualization its dual,
the part function.

$$
\Phi : N \longrightarrow C
\qquad
\Psi : C \longrightarrow N
$$

The reconstruction criterion for the presented sensation is

$$
(\Psi \circ \Phi)(p) \approx p.
$$

This expresses the aim of reconstruction. It does not assert that the
two functions are exact mathematical inverses. A selective look may
reconstruct only its examined domain. In the implementation, `cognize()`
and `imagine()` traverse the orders. `conceptualize()` and `visualize()`
operate at one level. Attention can select a conceptual whole for reasoning
without invoking visualization at all.

**No general time advance is required.** The opening uses present evidence
only. Hold request, weights and input fixed and vary only the delayed
state. Selection, gain, both evidence lanes and reconstructed percepts
must be identical. In later thought the delay may supply context. A
computational tick spent expressing an implication does not move the
subject of that thought into the future.

[Verb learning](../../bin/VerbLearning.py) uses two already observed states.
Learn the relation from the earlier state to the later one and its tied
reverse from the later state to the earlier one. A person can voluntarily
apply a learned verb to consider a possible outcome. The model has no
obligation to guess the next sensation, symbol or sentence.

### Surprise and learning

Compare an independently supported implication with external evidence
for the same present address **before** averaging. Retain excess and
omission separately for each evidence lane. An examined absence can
supply omission. An unexamined address cannot. Surprise informs attention
and reports disagreement. It does not replace the arriving content or
define a universal error-minimization objective.

For a missing-content lesson, remove the target before propagation,
including derived activations and delayed copies. Use it only to grade
reconstruction. The accumulated field must never teach itself. A voluntary
counterfactual earns no observation credit. Preserve the current task,
reconstruction, answer, legality and round costs. Test the chooser's
ability to select useful evidence with cognition frozen and the graph's
ability to reconstruct with a fixed request. A policy that avoids looking
must not improve its score by avoiding disagreement.

### Watching imagination and dreaming

*Post-Item 1.0 research (does not gate Item 1.0 closure).*

A proposed Transparent AI display would let us watch the model imagine.
Render five synchronized views for each round, using the same sensory
coordinates for the first three so we can see what each source contributed.

| View | What to show |
|---|---|
| Observation | External percepts and the places actually examined by `look()` |
| Imagination | The sensory contribution of `imagine()` before averaging |
| Experience | The accumulated sensory field since `blink()` |
| Thought | Active concepts, their relations and the operation Attention chose |
| Action | The stroke and resulting motor canvas |

[Sleep](../../bin/Sleep.py) already supports memory replay. We propose a
dreaming experiment in which a recalled episode stimulates Cognition.
Let `imagine()` give it sensory expression, then let `cognize()` examine
the result. A newly salient detail might call up another memory and carry
the scene forward without external input. Leave the observation view empty
during such a sequence. Mark recalled and imagined contributions separately
so we can follow where the dream departs from the remembered episode.

### Shankar and Golden Rule learning in dreams

Could [Shankar](../Personalities.md) learn the Golden Rule while dreaming?
Try reversing time in a remembered encounter. Start from what happened
to the person acted upon and trace the learned action backward to the
conditions that made it possible. Then let that person act on the original
subject in an imagined continuation.

For example, Alec helps Bea cross a stream. Begin with Bea safe on the
far bank and trace her arrival back to Alec offering a hand. From Bea’s
position, imagine her reaching back to help Alec across. The object of
the first action becomes the subject of the next. In this reading of
[dependent co-origination](../Buddhism.md), Bea reclaims her agency.
Alec’s help puts Bea in a position to help him, and her response changes
what he can do.

Reversing the order of events alone leaves the participants’ roles intact.
Test whether backward replay helps Shankar discover the exchange of roles
by comparing ordinary replay, backward replay, explicit perspective
exchange and their combination. On unfamiliar encounters, check whether
Shankar can consider a reciprocal action while still reporting who
actually helped whom. Keep imagined actions out of the historical record
and give them no additional evidential trust. Whether coherent dreams
emerge or improve learning remains an open question.

## 7. Review of existing expectation mechanisms

| Existing mechanism | Proposed role | Condition for changing the live path |
|---|---|---|
| [OccurrenceCredit](../../bin/LookForecast.py) | Grade the selected region as present reconstruction. Reuse a compatible downward read. | Preserve request and location gradients and learning where to look. Count actual descents. |
| [LookForecast](../../bin/LookForecast.py) | Retain present-context completion, withheld masks and surprise accounting. | Changing only a concealed target must leave the reconstruction from visible context unchanged. |
| [ConceptExpectation](../../bin/Expectation.py) | Test whether recurrent conceptual activity supplies the implications used by Attention. | Preserve omitted-property learning, and unreinforced S0 and relational S1 [sleep replay](../../bin/Consolidation.py). |
| [PerceptExpectation](../../bin/Expectation.py) | Express selected implications through imagination. Audit the existing history-based arrival objective. | Preserve present sensory reconstruction and legitimate temporal context without requiring next-arrival prediction. |
| [SymbolExpectation](../../bin/Layers.py) | Retain contextual activation and spreading among related symbols. Separate any future-symbol objective for review. | Test comprehension, delayed relations, word and field completion and document boundaries. |
| [IdeaRead](../../bin/IdeaRead.py) | Review as intuition, an immediate reading of the presented situation. | Preserve the independent opening input and detached meaning teacher. Test for duplicate supervision with intuition. |

The current auxiliary objectives require an audit even with prediction
trials disabled. Remove one mechanism at a time only after its legitimate
function has been demonstrated elsewhere.

## 8. Integration order and release gates

**Parallel work now.** Keep the isolated accumulator and independent
experiments off the live loop while Gemini works on Item 1.0. Record the
exact parent for every comparison.

**Serialize live integration.** Rebase after the changes to salience,
field reversal, Sigma/Pi, motor read and sentence credit are integrated.
Staged rollout order:
1. **Synchronous conceptual selection + on-demand projection:** keep round
   execution synchronous while verifying four-network ownership, conceptual
   selection before menu scoring, and skipped downward traversals on
   non-sensory ticks.
2. **Paintable static `SensoryField` + semi-permeable filter + `blink()`:**
   materialize the fixed-shape sensory surface written by percepts from below
   (`look()`) and concepts from above (`imagine()`), keeping separate
   `observed` and `imagined` records until `blink()`, exposing `(observed,
   imagined, surprise)` after the OA pass, and blending on read via the filter
   parameter $\pi$.
3. **Pipelined execution & fallback:** fix three-way execution
   (`{Attention}` followed by `{Cognition, Sensation, Action}` under
   `pipelinedRounds`) and measure per-network runtime share and hardware overlap
   at `B=4` and `B=8` first. Then evaluate four-way lagged execution with
   registered commands behind a separate disabled-by-default extension of
   `pipelinedRounds`. **Fallback:** if four-way execution does not outperform
   three-way on throughput, latency, or credit (e.g., on single-queue MPS or
   short episodes), retain **`{Attention}` followed by `{Cognition, Sensation,
   Action}`** rather than `{Cognition}` followed by `{Attention, Sensation,
   Action}`, because Attention is lightweight, avoids issuing-lag on Sensation
   and Action, and lets the three heavy networks execute or fuse together from
   one committed snapshot.
4. **Incremental expectation audit & documentation pass:** retire redundant
   expectation mechanisms one at a time only after parity receipts, then
   complete the documentation pass.

Preserve checkpoint loading, operator indices and bit-identical default
behavior. Persist address ownership, counts, pending work and any source
information required to resume an active episode.

0. **Measure the opportunity first.** The live `pipelinedRounds` mode already
   chooses percept, concept and motor work in one round, so the main new
   overlap is Attention itself. Before building registered commands, report
   the share of round time spent in each network at B=4 and B=8, and whether
   MPS overlaps their kernels at all. State the gain expected from four-way
   execution and the latency added by issue and drain.
1. **Verify network ownership.** Hold the shared encoding and explicit
   working memory fixed. Force `look()` and vary Attention’s choice head.
   The sensory request must stay identical. Vary the sensory request head
   and check that the same round’s operator scores stay identical.
   Verify that request loss still trains Sensation.
2. **Conceptual selection first.** Hold the observation constant and vary
   relevant implications or goals after opening. Show a change in choice
   without rendering the full sensory field. Hold the request constant and
   check the opening invariant separately. Verify that an unexpected
   external stimulus can redirect attention.
3. **Projection on demand.** Count downward traversals by purpose. A
   thought-only choice must not trigger a sensory projection just to score
   the menu. Compare a requested detail, an implied detail and an observed
   detail that disagree. Verify no leakage from withheld evidence.
4. **Registered execution.** Compare a serial reference using the same
   snapshots and registered commands with all 24 orders of the four
   networks and then concurrent execution. Hold each network’s random
   draws constant within the comparison. Verify that changing a newly
   issued command cannot affect execution until the next tick.
   Require output, gradient, delay, receipt and credit parity. Include
   simultaneous look and imagine, enqueue and refill, blink, a stalled
   lane, early done and mid-pipeline resume. Schedule a consumer for a look
   that finds nothing and check that it becomes a `NOP()`, that the lane
   continues and that completion drains. Check the same for two commands
   that wait on each other. A new observation cannot
   alter this tick's motor stroke or imagined contribution.
5. **Learning and performance.** Compare baseline, conceptual selection,
   optional visualization and accumulation independently. Run unseeded
   opening and naming lessons. Report held-out accuracy, useful rounds,
   coverage, blink and stop rates and failures. Check whether Attention
   learns to schedule independent work from readiness signals. Track
   stalls, `NOP()`s, duplicate commands and useful work per network. Preserve existing gates.
   Reject speedups obtained by seeing less or stopping prematurely.
   Test the filter at several permeabilities. Clear evidence must keep its
   sign however often its contrary is imagined, ambiguous evidence may be
   tipped, and a report of what was observed must not change.
6. **Hardware verification.** Measure fixed schedules at B=4 and B=8 with
   one warmup and at least four measured bricks. Compare serial, three-way
   and four-way throughput, latency and measured overlap. Report inverse calls,
   host reads, graph breaks, recompiles, memory, simultaneous looks and
   strokes, and ticks with all four networks active. Run eager CPU, fullgraph AOT and CPU Inductor
   first. Antigravity verifies bf16 MPS Inductor on ArborStudio.

### Required documentation pass

Before closing this Item 1.0 work, reconcile the following documents and
their diagrams with the implementation. Mark proposed capabilities and
cite tests for demonstrated behavior.

- [Architecture](../Architecture.md) and [Attention](../Attention.md).
  Show the four networks and their responsibilities. Most reasoning can
  stay in Cognition. Attention chooses operations, Sensation forms the
  request and Action forms the stroke. Explain when a conceptual implication
  guides a choice without any visualization.
- [Model loop](../ModelLoop.md). Trace a worked example through the lagged
  pipeline. Show how `imagine()` can expose subsymbolic detail and how
  `cognize()` might discover a previously unrecognized whole or relation
  in that detail. Explain what can be learned from the exercise and what
  still requires independent observation.
- [Philosophy](../Philosophy.md) and [Expectation retention](../ExpectationRetention.md).
  Distinguish implications of the present situation from those of a
  voluntarily supposed situation. Walk through a plan in which a learned
  action changes the supposed situation, imagination supplies possible
  future sensory input, and Cognition examines the consequences before
  choosing another step. Preserve the source of imagined evidence throughout.
  Explain why neither a pipeline delay nor voluntary rehearsal requires
  continuous prediction of the next input. Record which existing expectation
  mechanisms remain and what each contributes.
- [Personalities](../Personalities.md) and [Buddhism](../Buddhism.md).
  Connect the [dreaming experiment](#watching-imagination-and-dreaming)
  to Shankar’s perspective exchange. Distinguish the proposed learning
  experiment from the interpretation in terms of agency.

Check terminology, diagrams and cross-links together. Record the reviewed
documents, outstanding discrepancies and `test/test_doc_links.py` result
in [Testing](../Testing.md) before marking the pass complete.
