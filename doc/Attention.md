# Attention, `look` and `act`

Sensory Cortex and Attention Cortex are graph computations at opposite ends
of the stable graph. Motor Cortex operates beside Sensory Cortex at
order zero. CognitiveState holds the history shared across the three cortices.

## Compact attention

With `BASICMODEL_STM=compact` the four-cortex controller calls

```python
heads, headOrders, operation = attention(cortex, STM)
```

- `cortex` contains the live graph `[B,V,2]` after blending evidence and
  priming. `STM` is the [compact forest](STM.md#compact-comparison) with
  prefix vectors, truth poles, timestamps and the previous head requests.
  Cortex itself reads only the graph.
- `heads` contains signed points `[B,H,D]`. Each has an explicit continuous
  order in `headOrders` of shape `[B,H]`. The pump projects these points
  for descent and the unit delay.
- `operation.scores` contains one score per available operator before
  masking. The bank also carries idle scores and the learning records.
  Grammar applies legality and selects the action.

The default compact setting `BASICMODEL_ATTENTION_GRAPH=full` reads every
vertex. Attention sums code vectors weighted by support minus opposition,
dividing by total absolute weight floored at one. This costs O(BVD).
Each head adds its previous point to that cue and queries STM by content.
A miss contributes zero. Activation affects selection only. Truth polarity
applies to the retrieved point independently.

For review, check the information retained by the fixed-width learning
record. Its last 24 coordinates pool the STM reads into 16 features and
the graph cue into eight. The operator critic also sees the individual
STM reads. This replaces contact in the compact path. Train fresh when
comparing with the paired controller because the critic inputs have changed.

`BASICMODEL_ATTENTION_GRAPH=compressed` passes only the 200 graph features
and removes the global cue. Heads still query STM using their previous
points. Compare accuracy and retention before adopting this ablation.
The paired ring remains the default comparison path.

## Head execution

One `SummitHeads` network reads Attention Cortex every round.
`architecture.attentionHeads` defaults to one. Each head emits a whole
idea and order. Its `.where` selects either an input location or a motor
destination. Motor heads contribute no sensory request. The strongest
motor point supplies pressure from its peak absolute content, bounded
by one. An unlocated point, a location alone or a full canvas is silent.
No turn schedule chooses between reading and acting. The two components
of each address phase start with the same receptive field. A shared gain
then changes their amplitude while preserving the decoded location.

The intent travels with `GraphPump.Descent`. Grammar inversion and the
Σ/Π reverse pass supply the ordered motor responses. Motor Cortex commits
them after the reverse pass returns. The current tick registers the last
accepted stroke and its local credit before the next ascent. A silent
round leaves the canvas unchanged and returns zero feedback.

A look acquires implicitly. The eight slots of `trace` cache graph evidence
and the aligned slots of `focus` carry internal ideas and external requests
for all `architecture.attentionHeads`. The record after the clock, stroke
and latch seats exposes those points through `Proprioception.summit_record`.
The former 64 focus seats are retired. `SummitHeads.project_heads` compares
whole ideas to the concatenated basis in one matrix multiplication. Only
the newest extension descends. `activate(τ)` reuses a cached pair directly.

## Default schedule

[The Model](Architecture.md#overview) runs four networks. Cognition supplies
the committed conceptual field. Attention selects work. Sensation forms
the request and Action forms a stroke. They share an encoding of the
snapshot, with distinct trained heads for choice, request and stroke.

| Network | Class | Reads | Gives |
| --- | --- | --- | --- |
| Cognition | [CognitiveState](../bin/CognitiveState.py) and [graph operations](../bin/SentenceAttends.py) | concepts, delays, STM and confirmed receipts | updated concepts, tree and memory proposals |
| Attention | [AttentionNetwork](../bin/AttentionNetwork.py) | the cognitive state and the STM state, and nothing else | the scores of the menu `[B, R]` |
| Sensation (`look`) | [LookNetwork](../bin/LookNetwork.py) | the shared encoding and percept rows | two-lane intension `(ask, ask_against)` `[B, concept_dim, 2]` → concept request `[V, B, 2]` |
| Action (`act`) | [MotorNetwork](../bin/MotorCortex.py) | Summit intent and the ordered order-zero response from Descent | opaque strokes, pressure, placement and feedback |

The [proposed alternation of Attention and Cognition](plans/2026-12-15-attention-and-cognition.md)
would separate automatic sensory and motor writes from deliberate focus.
The following schedules describe the current implementation.

## Execution schedules

```text
Single pump Ascent → Attention and direct operation → descent → commit
```

The single pump is the only schedule. The three-way and four-way pipelined
schedules (`pipelinedRounds`, `laggedRounds`, `synchronousRounds`) were
removed on 2026-12-21: they could not join a loop in which Attention writes
the graph and the sensory and motor buffers
([what was removed](ModelLoop.md#registered-rounds)). Both settings of `twoWayPump` return after one tick.
The flag enables top-down world attention and its mental-error charge.

For example, seeing a cup can activate its handle in Cognition. Attention
can choose to examine that part from the committed concepts and priming
alone. [Selection tests](../test/test_item10_conceptual_selection.py)
check independent head gradients, withheld evidence and reconstruction.

## The shared encoding

[SharedEncoding](../bin/LookNetwork.py) reads one [CognitiveState](../bin/CognitiveState.py) each round. Its [Encoded](../bin/LookNetwork.py) tuple is parameter-free. The tree lives on the state for the duration of the choice.

| Part | Shape | What it is | Read by |
| --- | --- | --- | --- |
| `fields` | `[B, 4*concept_dim + 4]` | The symbols and the primed trace, each lane summarized as a normalized codebook centroid and a `log1p` mass. | Attention, `look`, `act` |
| `tail` | `[B, 8]` | The reserved tail seats (`bind_slice`, `compile_slice`), mean and max of each, with the seats' gradient. | Attention and `look` detached; `act` with the gradient |
| `proprio` | `[B, SEATS]` | The proprioceptive rows ([Proprioception](../bin/Proprioception.py)): the record. | Attention, `look`, `act` |
| `percepts` | `[B, 3*percept_seats]` | The percept rows of the state: each occurrence's own activity and what the last look lit of it on each lane. | `look` only |
| `stm` | `[B, stm_width]` | Ordered root records, separate left and right operand means, root offsets and depth. | Attention, `look`, `act` |

The percepts have `SharedEncoding.percept_seats` seats (256). A sentence's bank sets its own count of occurrences, so a state that holds more than the seats is refused with an error; no occurrence is dropped.

### Proprioception's rows

The subjective state is one modality: a record of the previous mental state, written each round and replacing the last ([Proprioception](../bin/Proprioception.py)). `Proprioception.rows(operators)` gives where each row lies, for a menu of `operators`:

| Rows | Count | What they hold |
| --- | --- | --- |
| `operators` | the menu | The primary operator for the previous round. Stage history retains all three choices. |
| `did_not_run`, `words_left`, `unit_pending`, `motor_room` | 4 | The chosen operator did not run; words are left unread; a unit was looked at and is not yet enqueued; there is room for a stroke. |
| `now` | `WHEN_WIRES` | The present of the clock, in the encoder's code. |
| `stroke` | `WHERE_WIRES` | The place of the last stroke, as motor cortex holds it with the stroke (`Proprioception.last_stroke`), clamped to 0 to 1. |
| focus idea | `FOCUS_SEATS` (64) | The focus idea of the last pump as one opaque vector (`GraphPump.idea_code`), silent where Attention named nothing. |
| own rows | `2 * LATCH_ROWS` (32) | The model's own rows, the for lanes and then the against lanes: what the descent wrote, faded by `primingDecay` (`Proprioception.carried`). |

Every row lies in 0 to 1 and none carries a gradient. The record takes the first rows of `SEATS` (256) and the focus idea and the model's own rows the last 96; `GraphPump.register` raises when a record would reach them. The rows on either side of the stroke are silent, so that a saved model's later columns keep their places. With `architecture.useProprioception` false the rows are silent.

Nothing beside the graph records where Attention looked. Each pump it writes its focus idea among these rows, where and when it looked inside the idea's trained content, and the next pump reads it there with the clock and the last stroke. The cost critic reads the same encoding and takes no place code of its own.

**The model's own rows.** Sixteen rows no sensor writes carry a state past the one-step delay. The way up reads them at order zero with the rest of the record, so a concept (a verb, say) can hold an entry on one. The one way down writes back what it asks of each, on two lanes (`GraphPump.manifest`), from the concepts as they stood before the way up divided them (`GraphPump.undivided`), held in 0 to 1; then every lane fades by `primingDecay`:

| What the descent asks of a row | What the row holds after |
| --- | --- |
| for, at each pump | `primingDecay`: it stands as long as it is lit |
| nothing | what it held, times `primingDecay` a pump |
| against and not for | nothing for; the against lane is set |
| both | both lanes |

The Sigma's way back is an inverse, so a concept that only reads a row asks back what it read, and the row fades. A state holds only while something beside the row keeps its concept lit (a cue, a pending mark, an operator). [test_attention_stage_a](../test/test_attention_stage_a.py) runs a verb's concept through thirty pumps of this loop.

[CarriedState](../bin/Proprioception.py) (`stm.proprioception`) owns the state carried from step to step that the record exposes: the active sentence's look history, the cognitive state as the last sentence's looks left it, and the sentence roots each tick names. The clock stays on `Memory.ModelState` (`stm.model_state`), with the looks' costs.

[TreeSymbols.nodes](../bin/TemporaryPools.py) exposes the native tree columns. The readout includes intension, occupancy, evidence, order, concept, activity, operator identity, ordered child offsets, `.where`, `.when`, `.state`, recency and remembered status. Each edge contributes once to its side’s mean. Distinct trees can share means, so the pending grammar read also follows the original links.

The ordinary tree readout observes detached values. `architecture.sharedEncodingGradient` controls whether `look` and `act` can return gradients to an explicitly differentiable readout. There is no optimizer state for the shared read.

## Attention

```
h        = relu(first(fields) + tail_proj(tail) + proprio_proj(proprio) + stm_proj(stm))
scores   = op_head · h + op_bias + read_scores(pending structure)
percepts = sigmoid(write · h + write_bias)
```

`AttentionNetwork.forward(cognitive_state)` returns the menu scores, percepts, shared readout and auxiliary heads. A standalone caller can also supply a raw tree when the state has none.

- The scores cover every operator of the one menu. `read_scores` ([TreeRead](../bin/TreeRead.py)) adds each operator's read of the pending structure of STM, the tree's rows in prefix order. [ComposeRounds.choose](../bin/Attention.py) takes the scores and applies legality; under learned legality invalid operations can incur a cost, subject to the schedule’s write reservations, and Attention learns from proprioceptive feedback.
- `tail_proj`, `proprio_proj`, `stm_proj` and `op_head` start at zero, so every score starts at zero.
- Attention keeps no memory beside the graph. Each round it reads the state and the tree, and what it did last is on their nodes and, for its own movements, on the proprioceptive record.

### Where attention meets evidence

Top-down attention $O$ and bottom-up evidence $I$ are combined in one function, `SensoryField.combine_top_down(bottom_up, top_down, b=1.0, alpha=0.0, mode='rational')`, in sensory cortex and at the conceptual orders alike. The default mode, `'rational'`, gives on each lane by itself

$$z = \frac{b\,I + O\,I + \alpha\,O}{b + 1 + \alpha},$$

with $b$ the weight of the world and $\alpha$ the attachment, the weight of what attention asks for by itself.

| $(I, O)$ | $z$ | At $b = 1$, $\alpha = 0$ | |
| --- | --- | ---: | --- |
| $(0, 0)$ | 0 | 0 | absent in both |
| $(1, 0)$ | $b / (b + 1 + \alpha)$ | 0.5 | unattended evidence |
| $(0, 1)$ | $\alpha / (b + 1 + \alpha)$ | 0 | attention alone |
| $(1, 1)$ | 1 | 1 | both |

With no attachment ($\alpha = 0$) the blend is $I\,(b + O)/(b + 1)$: where the evidence is absent the result is exactly absent, so a focus or an expectation lights nothing that was not found, and attention wide open on a lane, $O = 1$, leaves that lane exactly as it came. `b` may be infinite, which is the world alone. The two lanes do not meet: attention on one lane does nothing to the other.

`SensoryField.top_down_errors` gives how far each side stands from the blend, the mind's error $z - O$ and the world's error $z - I$. Each is the other with $(I, b)$ and $(O, \alpha)$ exchanged. Nothing in the pump reads them yet.

Three other modes are registered in `SensoryField.TOP_DOWN_MODES`, and a caller names one with `mode`. They read `alpha` alone, as the share that attention takes:

| Mode | Result on a lane |
| --- | --- |
| `'multiplicative'` | $I \cdot \operatorname{clamp}_{[0,1]}\bigl((1-\alpha) + \alpha\,O^p - (1-\alpha)\,O^{\bar p}(1 - O^p)\bigr)$: a gate, in which attention against a lane with nothing for it takes that lane away |
| `'quadratic'` | $(1-\alpha)^2 I + 2\alpha(1-\alpha)\,O I + \alpha^2 O$ |
| `'linear'` | $(1-\alpha)\,I + \alpha\,O$ |

Its callers:

| Where | Evidence | Attention | Mode and weights |
| --- | --- | --- | --- |
| The sensory gate before order zero (`SensoryField.encounter`, from `GraphPump.gate` and `BasicPercepts.occurrence_gate`) | the percepts' values | the last descent's expectation | `'rational'`, $\alpha = 0$, $b = (1 - \beta)/\beta$ for $\beta$ = `expectationBeta` (`SensoryField.world_weight`). This is $I\,((1 - \beta) + \beta\,O)$, the mix the gate had before, so the default $\beta = 0.1$ is $b = 9$ and $b = 1$ is $\beta = 0.5$ |
| The conceptual field before the descent (`GraphPump.attend`) | the field as the ascent and the operators left it | the focus idea | the same |
| The percept lanes under state attention (`ConceptualSpace._read_percept_lanes`) | each percept's presence | the row filter | `'multiplicative'`, $\alpha = 0$: what the input presents stays, and only a negation removes it |
| Proprioception's own rows (`Proprioception.carried`) | what each row holds | what the descent asks of it | `'multiplicative'`, $\alpha = 0$: a row asked against and not for is cleared |
| The sensory gate and the conceptual orders under `architecture.twoWayPump` (`GraphPump.gate`, `BasicPercepts.occurrence_gate`, `ConceptualSpace._compose_at_rows`) | the percepts' values, each order's candidates | the delayed return | `'multiplicative'`, $\alpha = \beta$ |

There is no XML switch for the mode: a caller passes it.

### The focus idea

With `architecture.attentionDownward`, Attention's downward head gives what it asks of each admitted concept row on each lane (`AttentionNetwork.emphasis`). Before the one descent of the pump, `GraphPump.focus_idea` keeps the `FOCUS_BUDGET` (16) strongest rows of the orders above zero (of every order, where the geometry holds none above), the strongest at one, and names no other. `GraphPump.highlight` lets that idea meet the field (the rational blend above): each named lane passes whole and the rest at $b/(b+1)$, in a stream whose idea names anything. The descent then carries the field down, and `GraphPump.idea_code` writes the idea to proprioception.

The read is not yet budgeted: the encoder still reads every admitted row.

### Dual chooser credit: cost-to-go and cost inversion

Under local learning (`noBackprop=true`, `sigmaPiCostCritic=true`, both now always enabled), credit assignment separates spatial/within-tick inversion from temporal control while keeping both halves local and backprop-free (see [FormalSpec.md](FormalSpec.md#dual-chooser-credit-cost-to-go-and-cost-inversion)):

| Surface | Domain | How credit is computed | Tape? |
| --- | --- | --- | --- |
| Perception & composition (`Sigma4`, `Pi4`, `LocalLearning.composition`) | Continuous, within a tick | Direct inverse (`sigma.reverse`, `pi.operator().inverse`, row pseudoinverse) from the immediate target | None |
| Discrete menu chooser (`OperatorCritic`) | Discrete menu (`argmin Q`) | [OnlineCredit](../bin/ViterbiCredit.py) fits the last action to its step cost plus the cheapest legal successor. The terminal decision receives the scored outcome once. | One decision per lane and sentence |
| Continuous downward focus (`network.downward`) | Continuous emphasis field | [LocalLearning](../bin/LocalLearning.py) inverts positive cost toward zero with `input_role='control'`. Only the preceding tick's issuer within the same sentence receives the correction. | One issuer per decision |

The production critic and downward head read the full shared encoding.
Terminal information can propagate one step farther per encounter. The
optional selected-edge inverse chain preserves the tree's structural
evidence without keeping a history of full input vectors.

### The age for reading in order

One rule of order remains. While the present source is being read, the ascent lights only the extents that begin at its next unread start (`Temporal.illuminate`, from the span of the tree's newest root, `GraphPump.last_place`). Echoing one word letter by letter at age 1.00 depends on it: without it the gate's echo fell from 19 of 19 to 17 of 19. Beyond that rule the order in which the words of a sentence are looked at is what the focus idea and the model's own rows learn. Reading several words in order is therefore asked only from the age of five (`Assessment.SERIAL_READING_AGE`, `Assessment.serial_reading`). The reading certificate (`Teacher.pretrain_reading`) measures a younger reader the same way and records `qualification` beside its score; a check of serial reading on such a reader reports "not qualified at that age" (the `age_outcome` fixture) in place of a pass or a failure.

### Residual into Attention

At the choice boundary, `CognitiveState.for_attention()` clears the base rows of the opening on the view passed to the shared encoder. The live symbols and primed trace remain available to the chooser. The percept seats retain each occurrence's own activity for `look`. The original opening remains available to field operations such as `everything`.

## `look`

`LookNetwork` owns the `look` query. It projects the shared encoding (`first`, `tail_proj`, `proprio_proj`, `percept_proj`, and optional `stm_proj`) into `requestReadWidth` ReLU units, masking inactive streams to zero (`rows`). Only `look` reads `encoded.percepts`; the present arrives on proprioception (`now`), the places already read stand on the graph's nodes (`encoded.stm`), and all four secondary projections start at zero.

- **Intension-only query (no spatial/temporal bypass heads):** `ask` and `ask_against` emit one two-lane intension `[B, concept_dim, 2]` in `ConceptualSpace`. No separate `where`, `where_end`, or `when` heads exist.
- **Cognition inversion:** Normalized codebook inner products plus `ask_bias` / `ask_against_bias` produce the concept request `[V, B, 2]`, while `Salience.event_band_asked` and `Salience.reverse_lanes` invert that two-lane intension downward through cognition to illuminate `.what`, `.where`, `.when`, and `.state` (`(sought, avoided)`).

## `act`

[MotorCortex](../bin/MotorCortex.py) uses the emitted point directly.
World and motor requests occupy separate readings of one graph descent.
The symbolic inverse uses the same
contraction coefficients as the forward grammar and retains a witness
for a lost operand. A nested clause in another temporal slot waits for
activation. After the model returns from Descent, `GraphPump.act` sends
the ordered order-zero responses to `MotorNetwork.junctions`. Both accepted
strokes contribute local credit. The last accepted stroke supplies the
next tick’s proprioception.

At sentence close, answer credit teaches a word or intensity point and
its motor address, including when the attempt was silent. Reading turns
and explicit silence withdraw motor addresses while preserving sensory
content. Local Sigma and Pi corrections propagate to the learned Cortex
inputs. `LocalTrainingStep.resolve` combines these proposals with operator
TD(0) per row. Conditioning discounts the same head's exploratory points
and their issuing context until reward arrives or the lane resets.

## Optimizer ownership

[BaseModel.objective_parameter_groups](../bin/Models.py) assigns `look_network` to the attention group, `attention_network` to the compose group with the pending-structure reader, and `motor_network` to the output group. Each consumer owns its tree input weights.

## Configuration

| Parameter | Meaning |
| --- | --- |
| `architecture.sensoryField` | Keep observed and imagined records and enable blink. Default false. |
| `architecture.sensoryPermeability` | Read-time weight of the mean image, above zero and at most one. Default 0.1. |
| `architecture.attentionWidth` | Width of Attention's hidden state. |
| `architecture.requestReadWidth` | Width of `look`'s hidden state. |
| `architecture.requestReadStart` | Start bias of the request's ask and of Attention's write head. |
| `architecture.useProprioception` | Whether the loop keeps proprioception's record. |
| `architecture.sharedEncodingGradient` | Allow gradients from `look` and `act` to a differentiable tree input. |

See [Params](Params.md) for defaults.
