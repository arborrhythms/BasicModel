# Attention, `look` and `act`: one chooser and two operator networks

*Specification, 2026-12-10. **Not built.** An Item 1.1 deliverable, to be built after [Complex WFFs and fork retirement](2026-12-10-complex-wff-and-fork-retirement.md) is complete. It records Alec's rulings of 2026-12-10 on what the attention network reads and produces, and proposes the detail needed to build them. Where a point is a proposal and not a ruling, it says so.*

## Decisions

Rulings (Alec, 2026-12-10):

1. **Names.** The network that chooses each round's operator is **Attention**. The operator that reads the input is **`look`**. `attend()` and "the chooser" are retired as names.
2. **Attention reads two structures.** The cognitive state, meaning the symbols and the delayed symbols, and STM. MTM reaches it only as the bind seats that are already part of the cognitive state. No other input is passed.
3. **Attention produces one thing.** The choice of operator.
4. **Attention can see what it has done.** An executed operator lights a node of its own in cognition, so the next round reads it as it reads any symbol. Operations on a chunk are also recorded on that chunk in STM, where they share its decaying activation.
5. **`look` has its own network.** It reads cognition and STM and forms the whole request: what to look for on each lane, and where and when. Attention neither hands it a place nor receives one.
6. **`act` has its own network.** It reads cognition and STM and forms the stroke: what to write and where.
7. **Every other operator is a function of the choice and the state of the round.** It takes no argument from any network.

Proposals (Claude), needed to build the rulings:

8. **Three seats for the loop state that lives on neither cognition nor STM**: input unread, a unit waiting in the sensory buffer, room in motor cortex ([The seats](#the-seats)).
9. **What the STM view gains** ([STM](#stm)).
10. **The three networks share one encoding of their inputs**, each with its own layers above it ([The shared encoding](#the-shared-encoding)).

## Names

| Now | After | Where |
| --- | --- | --- |
| "the chooser", for the round's choice | Attention | Documents; `separate_chooser` goes with its parameter |
| `attend()`, `attend` | `look()`, `look` | The operator's name on the menu (`operator_runs('attend')`, `choice['attend']`), every document |
| `RequestRead` | `LookNetwork` | [RequestRead.py](../../bin/RequestRead.py) |
| `AttentionNetwork` | `AttentionNetwork` | [AttentionNetwork.py](../../bin/AttentionNetwork.py); it gains a trunk of its own |
| `MotorNetwork` | `MotorNetwork` | [MotorCortex.py](../../bin/MotorCortex.py) |

The code already says "look" for the act of reading (`LookInputs`, `observe_look`, `look_history`), and makes the round's choice in [Attention.py](../../bin/Attention.py). The rename mostly brings the documents and the menu into line with it. Renaming `SentenceAttends.py` and `AttendBuffer` is left to the builder.

One sentence of the `.state` design changes with the name: `.state` is the two lanes written on a percept at `look`.

## The three networks

| Network | Reads | State of its own | Produces | Runs |
| --- | --- | --- | --- | --- |
| Attention | Cognition, STM | None | One score per operator on the menu | Every round |
| `look` | Cognition, STM | The place of its last look | The request: `.what` on each lane, `.where` start and end, `.when` | On rows that chose `look` |
| `act` | Cognition, STM | The place of its last stroke | The stroke: which concepts to emit, and `.where` | On rows that chose `act` |

No hidden vector passes from one network to another. They communicate only through cognition and STM, which all three read.

## What is read

### Cognition

The cognitive state is [`CognitiveState`](../../bin/CognitiveState.py). Two of its fields are read:

- **`symbols`**: the current field, the one the operators change.
- **`primed`**: the delayed, decaying trace.

Each is summarised as now: for each lane, the centroid of the lit rows against the codebook and the log of their mass (`RequestRead.given`).

This closes a gap in the code as built. The trunk reads `opened`, the open-attention field of the sentence, and `primed`. It does not read `symbols`. The current field reaches the choice only through a projection of the lit symbols inside the tree key, detached, and never reaches the request.

Whether the open field stays readable is an open question ([Open questions](#open-questions), 1).

### The seats

`CognitiveState` already reserves seats after the concept rows for the temporary symbols of `bind` (`bind_slots`). This spec adds a second reserved range after them, each seat with two lanes like any row.

| Seats | Count | Lane 0 | Lane 1 | Written by |
| --- | --- | --- | --- | --- |
| Action | One per operator on the menu | The operator ran in the last round | It was chosen in the last round and did not run | The loop, after the round executes |
| Input unread | 1 | Words are left | None are left | The sensory cortex |
| Unit waiting | 1 | A unit was looked at and not yet enqueued | None is waiting | The sensory buffer |
| Motor room | 1 | Motor cortex has room for a stroke | It is full | Motor cortex |

Rules:

- **What is written is what happened.** The action seat is lit for the operator that was executed, not for the scores. Under learned legality a choice that could not run is marked in `choice['failed']`; that lights lane 1.
- **The writes carry no gradient.** They are observations, as the place of the last look is now.
- **They decay like any symbol.** The seat is lit in `symbols` for one round and fades in `primed` at the same rate as the rest of the trace.
- **They are read directly, not pooled.** The bind seats are pooled into eight numbers (`RequestRead._tail_features`), which loses which seat is lit. These seats are read one value each.
- **They take no part in spreading activation** in this spec ([Open questions](#open-questions), 2).

The three state seats replace the loop-context flags that cannot be derived from STM, and the motor seat shows Attention a count that is used for legality today but is not among its inputs.

### STM

The view of STM is [`STMChunks.flat_view`](../../bin/Memory.py). Each node gives its intension, evidence, order, activity, and whether it holds an operator or a child. The view gains:

| Addition | Source | Why |
| --- | --- | --- |
| The node's `.where` and `.when` | `STMChunks.WHERE`, `WHEN`; in the view already, not read | The place of what was read. Replaces the Place input for Attention, and gives `act` the places of the things it may write about |
| Which operator made the node | `STMChunks.OPERATOR`; today only whether one did | A node made by `conjunction` and one made by `part` look the same now |
| The node's recency | `STMChunks.RECENCY` | The decaying activation of the chunk, which scales the next two entries |
| The last operator that took the node as operand | New field, `TOUCHED`, `[B, C]`, the menu row or `-1` | The history on the chunk (ruling 4). Written by the loop when an operator runs |
| Whether the node has been remembered | The per-node flag of [Complex WFFs](2026-12-10-complex-wff-and-fork-retirement.md#the-contract-of-remember) | `remember` leaves STM untouched there, so without the flag a remembered root looks like a fresh one |

Attention's read of pending structure is kept. For each operator on the menu it attends over the nodes by how well each node is what that operator takes (`TreeRead.read_scores`). It is the only read that depends on the operator, and it is part of how Attention reads STM.

The two histories cover different cases, and both are needed. `TOUCHED` records what was done to a chunk. The action seats record every operator, including those that touch no chunk: `cognize`, `nothing`, `act`, a `look` whose unit is not yet enqueued.

### The shared encoding

The summaries of the two fields, the seats, and the embedding of the STM nodes are computed once per round and read by all three networks. Each network has its own first layer above them.

The only learned part of the shared encoding is the embedding of an STM node (`stm_node` today). Proposal: it is shared, and one parameter, `architecture.sharedEncodingGradient` (`true` by default), says whether the losses of `look` and `act` train it. With `false` they read it detached and only Attention's credit trains it. The parameter exists because of the cost named under [Learning](#learning).

## Attention

```
h      = relu(first(cognition summaries, seats) + stm_proj(STM embedding))
scores = op_head · h + op_bias + read_scores(pending structure)
```

- `first`, `stm_proj`, `op_head` and `op_bias` are Attention's own. `op_head` and `op_bias` exist now; the trunk is new, since today Attention borrows `RequestRead`'s.
- Legality and sampling are unchanged ([`ComposeRounds.choose`](../../bin/Attention.py)).
- Nothing is added to `h` after the trunk.

## `look`

`look` is the present request reader, owned by the operator.

- **Reads**: the shared encoding, and the place of its own last look ([`ObservationState.request_state`](../../bin/Memory.py): the `.where` start and extent and the `.when` band).
- **Layers**: its own first layer, and the request layers that exist now: `ask` and `ask_against` with their biases, `where`, `where_end`, `when`. The rule that turns the request into a selection of percepts is that of [State attention](2026-12-10-open-state-attention.md), unchanged.
- **Runs**: only on rows that chose `look`, or a fragment operator, which also makes a look.

## `act`

`act` is the present [`MotorNetwork`](../../bin/MotorCortex.py), with two changes.

- **It reads STM.** It gains a projection of the shared STM embedding, starting at zero so that the stroke is unchanged until the projection is trained.
- **It no longer reads the place of the last look** (`where_in_proj`). It reads the place of its own last stroke, which motor cortex holds with each stroke, beside the cursor it reads now. The places of what was read reach it through the STM nodes.

## Every other operator

| Operand | Operators |
| --- | --- |
| The field | `parts`, `wholes`, `cognize`, `extend`, `intend`, `noun`, `verb`, `imagine` |
| The field, or the root | `visualize` |
| The root | `apply`, `remember`, `dequeue` |
| The field and the root | `intersection`, `union` |
| Nodes of STM, by position | Every tree rule |
| The buffer | `enqueue`, `conceptualize` |
| Nothing | `nothing`, `everything`, `done` |

The operands are those of the table of loop operators in [ModelLoop](../ModelLoop.md#loop-operators). For these the logic is in the sequence of choices. Attention narrows the field with one operator and applies the next to what is left.

## What goes

| Removed | Where | Replaced by |
| --- | --- | --- |
| Tree key | `round_key`, `OperationSelectionLayer.tree_read`, `_read_tree`, `symbol_projection`, `symbol_out`; `AttentionNetwork.tree_proj` | The trunk's read of `symbols` and of STM |
| Loop context | The six flags built in `_choose_round`; `loop_proj`, `loop_context_proj`, `LOOP_CONTEXT_DIM` | STM depth, and the three state seats |
| Place, as an input to Attention | `place_state` in `encode_round` | The `.where` and `.when` of the STM nodes; the place itself is `look`'s |
| Words left, as an input | `found` | The input-unread seat |
| The match of the request's `.where` against operator places | `op_where_scale`, `WhereRegistry.operation_where_codes` | `op_head` alone |
| The second scorer | `OperationSelectionLayer.menu_scores` for the loop's round, with `attention_proj` | `AttentionNetwork` is the one scorer of a round |
| `architecture.separateChooser` | [model.xml](../../data/model.xml), [model.xsd](../../data/model.xsd), nine test files | Nothing. The choice and the request no longer share a trunk |
| The request as an output of Attention | `AttentionNetwork.sensory_request`, `step` | `look` forms it |

The delimiter context is added to the tree key today and has no home after it goes ([Open questions](#open-questions), 3).

Removed parts leave no legacy path and no test. Checkpoints made before this change do not load into the three networks.

## Learning

| Network | Learns from |
| --- | --- |
| Attention | The credit of the sampled choice (`SentenceCredit.score_function`) |
| `look` | The losses that flow through the request, as now |
| `act` | The losses on the output, as now |

One cost is accepted. Today the choice is scored from a trunk that the request's gradient shapes. After the split Attention learns only from sampled credit, which is slower. `sharedEncodingGradient` returns part of the dense signal through the shared STM embedding; whether that is enough is to be measured in step 5.

## Order of work

Each step leaves the suite passing, with no fixed seed, no skipped test and no loosened tolerance.

1. **Rename.** `attend` becomes `look` on the menu and in every document. No behaviour changes.
2. **Write the history.** The seats, `TOUCHED`, and the remembered flag are written by the loop and read by nothing. Behaviour is unchanged; the tests check what is written.
3. **Give Attention its trunk.** It reads the shared encoding and scores with `op_head` and the pending-structure read. Everything under [What goes](#what-goes) is removed, with its tests.
4. **Give `look` and `act` theirs.** The request layers move to `look`, which runs only on rows that chose it. `act` reads STM and its own last place.
5. **Measure.** Against the run before step 3, on the same corpus and budget: the rate of choices that fail under learned legality, and the Item 1.1 learning gates. Report both runs.

## Acceptance checks

1. Attention's forward takes the cognitive state and the STM state and nothing else.
2. With the inputs held, changing any parameter of `look` or `act` leaves Attention's scores unchanged, and changing any parameter of Attention's own layers leaves the request and the stroke unchanged.
3. After a round, the action seat of the operator that ran is lit on lane 0 in `symbols`, and no other action seat is lit. After a choice that failed, lane 1 of its seat is lit.
4. A lit action seat appears in `primed` in the following rounds and fades at the rate of the trace.
5. Two rounds of `act` in a row give Attention different inputs on the second round than on the first.
6. `TOUCHED` holds the operator's menu row on each node it took as operand, and `-1` on a node no operator has taken.
7. Each state seat matches its source in every round: words left, a unit in the buffer, room in motor cortex.
8. The request is computed only for rows that chose `look` or a fragment operator.
9. `act`'s stroke is unchanged by STM while its STM projection is zero, and changes with STM once the projection is not zero.
10. `act`'s stroke does not change when only the place of the last look changes.
11. No source file, configuration file or schema names `separateChooser`, `tree_key`, `loop_context` or `place_state`.
12. Step 5's two runs are recorded in [Testing](../Testing.md).

## Documents to change when this is built

- [Attention](../Attention.md) is rewritten. It is already out of date: it says the request asks 0 on the against lane, and that `remember` clears STM.
- [ModelLoop](../ModelLoop.md): the Attention section, and `attend` throughout.
- [Glossary](../Glossary.md): Attention network, Request, and a new entry for `look`.
- [Operator catalogue](../OperatorCatalogue.md): `attend` becomes `look`.
- [State attention](2026-12-10-open-state-attention.md) and [Complex WFFs](2026-12-10-complex-wff-and-fork-retirement.md): the names. The latter also says the attention network reads the residual field after each `remember`; under this spec that field must be on the cognitive state to be read (Open questions, 1).

## Open questions

1. **The open field.** Ruling 2 names the symbols and the delayed symbols. The trunk reads the open-attention field of the sentence today, and Complex WFFs makes its residual, the part no remembered clause yet covers, an input. Recommendation: keep one further field on the cognitive state, the open field now and its residual after Complex WFFs, read by Attention and `look`. Without it neither can tell what of the sentence is still unexplained. This needs Alec's word.
2. **Whether action seats spread activation.** As ordinary concept rows they would let the graph learn what follows an action, but they would also change the field the operators act on, and reconstruction would meet activity that no percept explains. This spec keeps them as seats that are only read.
3. **The delimiter context.** It is a learned read made when a delimiter is looked at (`read_delimiter`), added to the tree key. Options: a fourth state seat, or nothing, on the ground that the delimiter was a percept and is in the trace. Not decided.
4. **Width.** All three networks take `architecture.requestReadWidth` (64) today. Whether Attention wants a different width from `look` is not known.

## Not examined

- The generate walk and the thought phase score their choices on the same chooser table as the loop (`generate_logits`). This spec covers the round's choice in the compose loop only.
- Which optimizer group owns each module after the split, and whether a shared STM embedding can belong to one group while three losses reach it.
- How `primed` is updated from round to round. The spec assumes a seat lit in `symbols` enters the trace as a concept row does.
- Departures. [Complex WFFs](2026-12-10-complex-wff-and-fork-retirement.md#credit-without-the-fork) changes how a sampled choice is credited; this spec assumes its outcome and adds nothing to it.
- The cost of the seats in the compiled loop, where the width of the cognitive state is fixed.
