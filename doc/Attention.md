# Attention, `look` and `act`

A round of the sentence loop runs three networks. Attention chooses the round's operator. `look` forms the request of a look. `act` forms a motor stroke. Each has its own layers; no hidden vector passes from one to another. They read one shared encoding of the round, computed once in [Attends._choose_round](../bin/SentenceAttends.py). The design and its acceptance checks are in the [plan](plans/2026-12-10-attention-look-act.md).

| Network | Class | Reads | Gives |
| --- | --- | --- | --- |
| Attention | [AttentionNetwork](../bin/AttentionNetwork.py) | the cognitive state and the STM state, and nothing else | the scores of the menu `[B, R]` and its own percepts `[B, own]` |
| `look` | [LookNetwork](../bin/LookNetwork.py) | the shared encoding (last look's place via proprioception) and percept rows | two-lane intension `(ask, ask_against)` `[B, concept_dim, 2]` → concept request `[V, B, 2]` |
| `act` | [MotorNetwork](../bin/MotorCortex.py) | the shared encoding, on whose proprioceptive rows the place of its own last stroke lies, and the symbols of the cognitive state, which it weighs | concept activations `[B, V, 2]` and the stroke's `.where` |

The [imagination and expectation proposal](plans/2026-12-15-imagination-and-expectation.md) places conceptual expectation before operator selection and renders selected implications in sensory space on demand. The sections below describe the live reader.

## The shared encoding

[SharedEncoding](../bin/LookNetwork.py) (`model.shared_encoding`) turns the cognitive state and the STM state into one [Encoded](../bin/LookNetwork.py) tuple each round. Its only trained layer is `stm_node`, the embedding of one STM node.

| Part | Shape | What it is | Read by |
| --- | --- | --- | --- |
| `fields` | `[B, 4*concept_dim + 4]` | The symbols and the primed trace, each lane summarized as a normalized codebook centroid and a `log1p` mass. | Attention, `look`, `act` |
| `tail` | `[B, 8]` | The reserved tail seats (`bind_slice`, `compile_slice`), mean and max of each, with the seats' gradient. | Attention and `look` detached; `act` with the gradient |
| `proprio` | `[B, SEATS]` | The proprioceptive rows ([Proprioception](../bin/Proprioception.py)): the record, and in the last `own` rows Attention's own percepts. | Attention, `look`, `act` |
| `percepts` | `[B, 3*percept_seats]` | The percept rows of the state: each occurrence's own activity and what the last look lit of it on each lane. | `look` only |
| `stm` | `[B, stm_width]` | Every node of the STM tree through `stm_node`, and the depth of the vine. | Attention, `look`, `act` |

The percepts have `SharedEncoding.percept_seats` seats (256). A sentence's bank sets its own count of occurrences, so a state that holds more than the seats is refused with an error; no occurrence is dropped.

### Proprioception's rows

The subjective state is one modality: a record of the previous mental state, written each round and replacing the last ([Proprioception](../bin/Proprioception.py)). `Proprioception.rows(operators)` gives where each row lies, for a menu of `operators`:

| Rows | Count | What they hold |
| --- | --- | --- |
| `operators` | the menu | The operator the last round drew. |
| `did_not_run`, `words_left`, `unit_pending`, `motor_room` | 4 | The chosen operator did not run; words are left unread; a unit was looked at and is not yet enqueued; there is room for a stroke. |
| `now` | `WHEN_WIRES` | The present of the clock, in the encoder's code. |
| `where` | `2*WHERE_WIRES` | The place last attended (`CarriedState.last_where`), as the where code of its two occupied endpoints (`Proprioception.where_code`). |
| `stroke` | `WHERE_WIRES` | The place of the last stroke, as motor cortex holds it with the stroke (`Proprioception.last_stroke`), clamped to 0 to 1. |
| `look_found`, `looks_found` | 2 | The look history in two values (`Proprioception.looks`): the last look found an occurrence, and the share of the sentence's looks that have found one. |

Every row lies in 0 to 1 and none carries a gradient. The record takes the first rows of `SEATS` (256) and Attention's own percepts the last; `Proprioception.seated` raises when a record does not fit the rows before the percepts. The place of the last look and the present, which `look` reads, are the `where` and `now` rows; no network has an input of its own for a place. With `architecture.useProprioception` false the rows are silent and no network reads a place.

[CarriedState](../bin/Proprioception.py) (`stm.proprioception`) owns the state carried from step to step that the record exposes: the place last attended, the active sentence's look history, the cognitive state as the last sentence's looks left it, and the sentence roots each tick names. The clock stays on `Memory.ModelState` (`stm.model_state`), with the looks' costs.

A node of STM is read as its intension, validity, evidence, order, activity, whether it has an operator and children, its `.where` and `.when`, which operator made it, its recency and whether it is remembered ([STMChunks.flat_view](../bin/Memory.py)).

`architecture.sharedEncodingGradient` (default true) says whether the losses of `look` and `act` train `stm_node`. When it is true the request's losses, Attention's credit and the output loss through `act` all reach it. When it is false `look` and `act` read the STM embedding detached, and Attention alone trains it.

## Attention

```
h        = relu(first(fields) + tail_proj(tail) + proprio_proj(proprio) + stm_proj(stm))
scores   = op_head · h + op_bias + read_scores(pending structure)
percepts = sigmoid(write · h + write_bias)
```

`AttentionNetwork.forward(cognitive_state, stm)` returns an `AttentionRound`: the scores, the percepts, and the encoding it read. Its width is `architecture.attentionWidth`.

- The scores cover every operator of the one menu. `read_scores` ([TreeRead](../bin/TreeRead.py)) adds each operator's read of the pending structure of STM, the tree's rows in prefix order. [ComposeRounds.choose](../bin/Attention.py) takes the scores and applies legality; under learned legality nothing is masked, and Attention learns what cannot run from the proprioceptive rows.
- `tail_proj`, `proprio_proj`, `stm_proj` and `op_head` start at zero, so every score starts at zero.
- The percepts are Attention's working memory. The loop seats them in the last proprioceptive rows, `AttentionNetwork.own` of them: the width of the write head, read from `architecture.attentionPercepts` when the network is built. `look` and `act` read them in the same round, and Attention reads them in the next. The write is not detached: a loss on the next round's scores, or on the same round's request, reaches `write`. The head starts silent: weights zero, bias `architecture.requestReadStart`.

### Residual into Attention

At the choice boundary, `CognitiveState.for_attention()` clears the base rows of the opening on the view passed to the shared encoder. The live symbols and primed trace remain available to the chooser. The percept seats retain each occurrence's own activity for `look`. The original opening remains available to field operations such as `everything`.

## `look`

`LookNetwork` owns the `look` query. It projects the shared encoding (`first`, `tail_proj`, `proprio_proj`, `percept_proj`, and optional `stm_proj`) into `requestReadWidth` ReLU units, masking inactive streams to zero (`rows`). Only `look` reads `encoded.percepts`; its last look's `.where` and `.when` arrive on proprioception (`where`, `now`), and all four secondary projections start at zero.

- **Intension-only query (no spatial/temporal bypass heads):** `ask` and `ask_against` emit one two-lane intension `[B, concept_dim, 2]` in `ConceptualSpace`. No separate `where`, `where_end`, or `when` heads exist.
- **Cognition inversion:** Normalized codebook inner products plus `ask_bias` / `ask_against_bias` produce the concept request `[V, B, 2]`, while `Salience.event_band_asked` and `Salience.reverse_lanes` invert that two-lane intension downward through cognition to illuminate `.what`, `.where`, `.when`, and `.state` (`(sought, avoided)`).

## `act`

`act` is the motor network. `MotorNetwork.stroke` weighs the symbols of the live cognitive state into concept activations and projects these to percepts on the motor canvas. Its Sigma–Pi stages use the shared encoding with trainable scales for the tail, STM and proprioceptive coordinates. The motor cursor places the stroke.

[Articulation](../bin/Articulation.py) supplies a second source of evidence for seated words. Each word learns a gain for its own response and a gain for other words in its context. The strongest remaining drive changes the log odds of looking, pushing, acting or finishing according to the unread words and pending unit. These adjustments start at zero. The ordinary chooser still selects the action. A text stroke needs a push of the corresponding word to use this projection. A single intensity can supply the same coordinates through an unambiguous reciprocal definition. A stroke spends evidence at the addresses it painted. The output objective grades these gains after rendering, including on trials where the chooser made no stroke.

## Optimizer ownership

In [BaseModel.objective_parameter_groups](../bin/Models.py), `look_network` and `shared_encoding` are in the `attention` group, `attention_network` is in the compose group with the chooser's pending-structure read, and `motor_network` is in the `output` group. A group names the one optimizer that steps a parameter; it does not limit which losses reach it. The backward takes the gradient of every objective on every optimizer parameter ([GradientProjection.backward](../bin/GradientProjection.py)), so the compose lesson through Attention and the output loss through `act` reach `shared_encoding.stm_node` beside the request's losses, and the `attention` optimizer alone steps it.

## Configuration

| Parameter | Meaning |
| --- | --- |
| `architecture.attentionWidth` | Width of Attention's hidden state. |
| `architecture.requestReadWidth` | Width of `look`'s hidden state. |
| `architecture.requestReadStart` | Start bias of the request's ask and of Attention's write head. |
| `architecture.attentionPercepts` | The number of Attention's own percepts, the last rows of proprioception (`AttentionNetwork.own`). |
| `architecture.useProprioception` | Whether the loop keeps proprioception's record. |
| `architecture.sharedEncodingGradient` | Whether `look` and `act` train the shared STM embedding. |

See [Params](Params.md) for defaults.
