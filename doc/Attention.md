# Attention, `look` and `act`

A round of the sentence loop runs three networks. Attention chooses the round's operator. `look` forms the request of a look. `act` forms a motor stroke. Each has its own layers; no hidden vector passes from one to another. They read one shared encoding of the round, computed once in [Attends._choose_round](../bin/SentenceAttends.py). The design and its acceptance checks are in the [plan](plans/2026-12-10-attention-look-act.md).

| Network | Class | Reads | Gives |
| --- | --- | --- | --- |
| Attention | [AttentionNetwork](../bin/AttentionNetwork.py) | the cognitive state and the STM state, and nothing else | the scores of the menu `[B, R]` and its own percepts `[B, OWN]` |
| `look` | [RequestRead](../bin/RequestRead.py) | the shared encoding and the place of its own last look | the request `[V + 2*WHERE_WIRES + WHEN_WIRES, B, 2]` |
| `act` | [MotorNetwork](../bin/MotorCortex.py) | the cognitive state, the shared encoding and the place of its own last stroke | concept activations `[B, V, 2]` and the stroke's `.where` |

## The shared encoding

[SharedEncoding](../bin/RequestRead.py) (`model.shared_encoding`) turns the cognitive state and the STM state into one [Encoded](../bin/RequestRead.py) tuple each round. Its only trained layer is `stm_node`, the embedding of one STM node.

| Part | Shape | What it is |
| --- | --- | --- |
| `fields` | `[B, 4*concept_dim + 4]` | The symbols and the primed trace, each lane summarized as a normalized codebook centroid and a `log1p` mass. |
| `tail` | `[B, 8]` | The reserved tail seats (`bind_slice`, `compile_slice`), mean and max of each. |
| `proprio` | `[B, SEATS]` | The proprioceptive rows ([Proprioception](../bin/Proprioception.py)): the record of the last round, and in the last `OWN` rows Attention's own percepts. |
| `percepts` | `[B, 3*PERCEPT_SEATS]` | The percept rows of the state. |
| `stm` | `[B, stm_width]` | Every node of the STM tree through `stm_node`, and the depth of the vine. |

A node of STM is read as its intension, validity, evidence, order, activity, whether it has an operator and children, its `.where` and `.when`, which operator made it, its recency and whether it is remembered ([STMChunks.flat_view](../bin/Memory.py)).

`architecture.sharedEncodingGradient` (default true) says whether the losses of `look` and `act` train `stm_node`. When it is false they read the STM embedding detached, and Attention alone trains it.

## Attention

```
h        = relu(first(fields) + tail_proj(tail) + proprio_proj(proprio) + stm_proj(stm))
scores   = op_head · h + op_bias + read_scores(pending structure)
percepts = sigmoid(write · h + write_bias)
```

`AttentionNetwork.forward(cognitive_state, stm)` returns an `AttentionRound`: the scores, the percepts, and the encoding it read. Its width is `architecture.attentionWidth`.

- The scores cover every operator of the one menu. `read_scores` ([TreeRead](../bin/TreeRead.py)) adds each operator's read of the pending structure of STM, the tree's rows in prefix order. [ComposeRounds.choose](../bin/Attention.py) takes the scores and applies legality; under learned legality nothing is masked, and Attention learns what cannot run from the proprioceptive rows.
- `tail_proj`, `proprio_proj`, `stm_proj` and `op_head` start at zero, so every score starts at zero.
- The percepts are Attention's working memory. The loop seats them in the last `OWN` proprioceptive rows. `look` and `act` read them in the same round, and Attention reads them in the next. The write is not detached: a loss on the next round's scores, or on the same round's request, reaches `write`. The head starts silent: weights zero, bias `architecture.requestReadStart`.

## `look`

`look` is the request network, owned by the operator. `RequestRead.look(encoded, state, rows)` runs its own first layer over the shared encoding and the place of its own last look ([ObservationState.request_state](../bin/Memory.py)), then the request layers: `ask` and `ask_against` (the sought and avoided lanes over concepts, a sigmoid of normalized codebook inner products), and `where`, `where_end` and `when` (the place).

The request is formed only for the rows that chose `look` or a fragment operator (`rows`). The units and the request of every other row are zero, and nothing those rows hold reaches the request.

`look` also reads the percept rows of the state (`percept_proj`). Its projections of the tail, the proprioceptive rows, the percept rows and STM start at zero.

## `act`

`act` is the motor network. `MotorNetwork.stroke` maps the live cognitive state to concept activations, and from those to percepts on the motor canvas. It reads the shared encoding's STM embedding through `stm_proj` and its proprioceptive rows through `proprio_proj`, both starting at zero, and the place of its own last stroke (`MotorCortex.last_stroke`, through `stroke_proj`). It reads nothing of the place of the last look.

## Optimizer ownership

In [BaseModel.objective_parameter_groups](../bin/Models.py), `request_read` and `shared_encoding` are in the `attention` group, and `attention_network` is in the compose group with the chooser's pending-structure read.

## Configuration

| Parameter | Meaning |
| --- | --- |
| `architecture.attentionWidth` | Width of Attention's hidden state. |
| `architecture.requestReadWidth` | Width of `look`'s hidden state. |
| `architecture.requestReadStart` | Start bias of the request's ask and of Attention's write head. |
| `architecture.attentionPercepts` | The number of Attention's own percepts, the last rows of proprioception (`Proprioception.OWN`). |
| `architecture.sharedEncodingGradient` | Whether `look` and `act` train the shared STM embedding. |

See [Params](Params.md) for defaults.
