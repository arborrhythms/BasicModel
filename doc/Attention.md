# Attention, `look` and `act`

With the opt-in [single pump](plans/2026-12-16-single-pump-cognition.md#direct-enqueue),
sensory activity is part of Cognitive State. `enqueue()` pushes the
strongest concept from the current ascent directly onto STM. It can run
on the first turn. The preceding pump’s descent directs attention by
changing how evidence enters this ascent.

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
| Action (`act`) | [MotorNetwork](../bin/MotorCortex.py) | the shared encoding, on whose proprioceptive rows the place of its own last stroke lies, and the symbols of the cognitive state, which it weighs | concept activations `[B, V, 2]` and the stroke's `.where` |

The [proposed alternation of Attention and Cognition](plans/2026-12-15-attention-and-cognition.md)
would separate automatic sensory and motor writes from deliberate focus.
The following schedules describe the current implementation.

## Execution schedules

```text
Single pump Ascent → Attention and direct operation → descent → commit
Default     Attention → one selected operation → commit
Three-way   Attention → [Cognition | Sensation | Action] → commit
Four-way    [Attention issues next | Cognition | Sensation | Action] → commit
```

Use `pipelinedRounds=true` for three-way execution. Adding
`laggedRounds=true` registers the commands for the next tick. Both
default off. The three choices have independent idle scores. A pending
unit can depart while a look refills its slot. A done choice cancels
siblings in its own command. Reservations keep incompatible writes apart.
The [registered trace](ModelLoop.md#registered-rounds) explains timing.

For example, seeing a cup can activate its handle in Cognition. Attention
can choose to examine that part from the committed concepts and priming
alone. Sensation decides which percepts to request. With `projectOnDemand`
enabled, eager dispatch skips unused projections on thought-only ticks.
Whole-loop capture retains masked work. [Selection tests](../test/test_item10_conceptual_selection.py)
check independent head gradients, withheld evidence and reconstruction.
[Stage 3 tests](../test/test_item10_stage3.py) check read order. Physical
kernel overlap requires a device trace.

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
| `now` | `WHEN_WIRES` | The present of the clock, in the encoder's code. The clock counts pumps (`GraphPump.pump_time`), so the row changes with every pump of a pass, while the sensed input keeps the time at which it was sensed. |
| `stroke` | `WHERE_WIRES` | The place of the last stroke, as motor cortex holds it with the stroke (`Proprioception.last_stroke`), clamped to 0 to 1. |

Every row lies in 0 to 1 and none carries a gradient. The record takes the first rows of `SEATS` (256); `Proprioception.seated` raises when a record does not fit them. What Attention lit, and where, is no part of the record: its activation and its `.where` stand on the graph's nodes, and the place last attended is the `.where` of the newest root (`GraphPump.last_place`), which Attention's turn and the cost critic read there. The rows on either side of the stroke are silent, so that a saved model's later columns keep their places. With `architecture.useProprioception` false the rows are silent.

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

### Attention's turn

Reading order is taught, not wired. `AttentionNetwork.saccade` is a Sigma/Pi stack from one `.where` code to another. Each pump `GraphPump.turn` reads the place last attended from the graph (`GraphPump.last_place`: the `.where` of the newest root, zero for an empty tree) and the stack makes of it an idea of the next place, in the same code. The idea is matched to the code of each candidate place, and the match is a gain on the candidates of `ConceptualSpace.select_concept`: one at the place Attention turns to most, less elsewhere. The gain weighs the evidence of a place and adds none, so it settles which of several equal candidates is taken and cannot take an absent one. The last stage of the stack starts at zero, so an untaught turn leaves every place equal.

The turn has one lesson: a reading that is shown. Where a lesson supplies the reading (`AttentionLesson.supplied_reading`), each pump's shown place costs the turn its surprise among the candidates (`output.turn`, weight `GraphPump.TURN_LESSON_WEIGHT`). A lesson names a word, so the shown place is the word's own extent and not the parts within it. Free reading supplies nothing and teaches the turn nothing.

### Residual into Attention

At the choice boundary, `CognitiveState.for_attention()` clears the base rows of the opening on the view passed to the shared encoder. The live symbols and primed trace remain available to the chooser. The percept seats retain each occurrence's own activity for `look`. The original opening remains available to field operations such as `everything`.

## `look`

`LookNetwork` owns the `look` query. It projects the shared encoding (`first`, `tail_proj`, `proprio_proj`, `percept_proj`, and optional `stm_proj`) into `requestReadWidth` ReLU units, masking inactive streams to zero (`rows`). Only `look` reads `encoded.percepts`; the present arrives on proprioception (`now`), the places already read stand on the graph's nodes (`encoded.stm`), and all four secondary projections start at zero.

- **Intension-only query (no spatial/temporal bypass heads):** `ask` and `ask_against` emit one two-lane intension `[B, concept_dim, 2]` in `ConceptualSpace`. No separate `where`, `where_end`, or `when` heads exist.
- **Cognition inversion:** Normalized codebook inner products plus `ask_bias` / `ask_against_bias` produce the concept request `[V, B, 2]`, while `Salience.event_band_asked` and `Salience.reverse_lanes` invert that two-lane intension downward through cognition to illuminate `.what`, `.where`, `.when`, and `.state` (`(sought, avoided)`).

## `act`

`act` is the motor network. `MotorNetwork.stroke` weighs the symbols of the live cognitive state into concept activations and projects these to percepts on the motor canvas. Its Sigma–Pi stages use the shared encoding with trainable scales for the tail, STM and proprioceptive coordinates. The motor cursor places the stroke.

[Articulation](../bin/Articulation.py) supplies a second source of evidence for seated words. Each word learns a gain for its own response and a gain for other words in its context. The strongest remaining drive changes the log odds of looking, pushing, acting or finishing according to the unread words and pending unit. These adjustments start at zero. The ordinary chooser still selects the action. A text stroke needs a push of the corresponding word to use this projection. A single intensity can supply the same coordinates through an unambiguous reciprocal definition. A stroke spends evidence at the addresses it painted. The output objective grades these gains after rendering, including on trials where the chooser made no stroke.

In the single pump `act` is chosen at each round for the word then held. A word whose learned choice is to stay unsaid gets no support for `act` while the sentence holds a word to say, and it leaves nothing pending. Strokes accumulate on the canvas until `done`.

The output and the reconstruction have separate targets and separate places. For `say Felix` the reconstruction is `say Felix` at the places of the input. The output is `Felix`, written from the start of its own canvas: each stroke begins at the byte after the strokes already painted, plus the motor's learned displacement. The cost of the output teaches the motor. The cost of the reconstruction teaches the order-zero Sigma.

## Optimizer ownership

[BaseModel.objective_parameter_groups](../bin/Models.py) assigns `look_network` to the attention group, `attention_network` to the compose group with the pending-structure reader, and `motor_network` to the output group. Each consumer owns its tree input weights.

## Configuration

| Parameter | Meaning |
| --- | --- |
| `architecture.pipelinedRounds` | Enable compatible same-tick choices. Default false. |
| `architecture.laggedRounds` | Issue next-tick commands. Requires pipelined rounds. Default false. |
| `architecture.projectOnDemand` | Skip unused projections outside whole-loop capture. Default false. |
| `architecture.sensoryField` | Keep observed and imagined records and enable blink. Default false. |
| `architecture.sensoryPermeability` | Read-time weight of the mean image, above zero and at most one. Default 0.1. |
| `architecture.attentionWidth` | Width of Attention's hidden state. |
| `architecture.requestReadWidth` | Width of `look`'s hidden state. |
| `architecture.requestReadStart` | Start bias of the request's ask and of Attention's write head. |
| `architecture.useProprioception` | Whether the loop keeps proprioception's record. |
| `architecture.sharedEncodingGradient` | Allow gradients from `look` and `act` to a differentiable tree input. |

See [Params](Params.md) for defaults.
