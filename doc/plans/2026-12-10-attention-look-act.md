# Attention, `look` and `act`: one chooser and two operator networks

*Specification, 2026-12-10. **Steps 1 to 5 are built; step 6, the measurement, is not run.** An Item 1.1 deliverable, to be built after [Complex WFFs and fork retirement](2026-12-10-complex-wff-and-fork-retirement.md) is complete. It records Alec's rulings of 2026-12-10 and 2026-12-11 on what the attention network reads and produces, and proposes the detail needed to build them. Where a point is a proposal and not a ruling, it says so.*

## Decisions

Rulings (Alec, 2026-12-10):

1. **Names.** The network that chooses each round's operator is **Attention**. The operator that reads the input is **`look`**. `attend()` and "the chooser" are retired as names.
2. **Attention reads two structures.** The cognitive state, meaning the symbols and the delayed symbols, and STM. MTM reaches it only as the bind seats that are already part of the cognitive state. No other input is passed.
3. **Attention produces two things.** The choice of operator, and the values of a small number of neurons of its own, written each round as order-zero percepts.
4. **Attention can see what it has done.** An executed operator lights a node of its own, so the next round reads it. What else Attention wants to carry from round to round it writes on its own percepts. No state is stored on STM for Attention.
5. **`look` has its own network.** It reads cognition and STM and forms the whole request: what to look for on each lane, and where and when. Attention neither hands it a place nor receives one.
6. **`act` has its own network.** It reads cognition and STM and forms the stroke: what to write and where.
7. **Every other operator is a function of the choice and the state of the round.** It takes no argument from any network.
8. **The open look is a `look`.** It is made by calling `look` with the full request, through the same code as every other look, and its result is held in the sensory cortex like theirs. No open field is passed to any network as an input of its own.

9. **These percepts are proprioception, and the graph may make whatever use of them it will.** Proprioception was left out of the model. Attention is the one thing added to the conceptual state from subjective experience.
10. **`look` and `act` read them.** Both networks are clients of the network's activation.
11. **There is no delimiter context, and delimiters return percepts like anything else.** Attention knows nothing of delimiters as such. A look that lands on a delimiter returns its percepts into the sensory buffer and changes the field like any other look, and the model learns delimiters as percepts as it learns any other; that will take longer to train.
12. **Attention's hidden layer has a width of its own**, `architecture.attentionWidth`.

Proposals (Claude), needed to build the rulings:

13. **The loop's record of the last round is proprioception as well**: which operator was chosen, whether it ran, and three rows for the loop state that lives on neither cognition nor STM ([Proprioception](#proprioception)). Ruling 4 asks for a node for each executed operator; making those nodes percepts of the same kind as Attention's own gives one rule for both.
14. **What the STM view gains** ([STM](#stm)).
15. **The three networks share one encoding of their inputs**, each with its own layers above it ([The shared encoding](#the-shared-encoding)).

## Names

| Now | After | Where |
| --- | --- | --- |
| "the chooser", for the round's choice | Attention | Documents; `separate_chooser` goes with its parameter |
| `attend()`, `attend` | `look()`, `look` | The operator's name on the menu (`operator_runs('attend')`, `choice['attend']`), every document |
| `RequestRead` | `LookNetwork` | [LookNetwork.py](../../bin/LookNetwork.py) (renamed, with the module; the model's attribute is `look_network`, and a checkpoint's `request_read.*` keys are moved to `look_network.*` at load) |
| `AttentionNetwork` | `AttentionNetwork` | [AttentionNetwork.py](../../bin/AttentionNetwork.py); it gains a trunk of its own |
| `MotorNetwork` | `MotorNetwork` | [MotorCortex.py](../../bin/MotorCortex.py) |

The code already says "look" for the act of reading (`LookInputs`, `observe_look`, `look_history`), and makes the round's choice in [Attention.py](../../bin/Attention.py). The rename mostly brings the documents and the menu into line with it. Renaming `SentenceAttends.py` and `AttendBuffer` is left to the builder.

One sentence of the `.state` design changes with the name: `.state` is the two lanes written on a percept at `look`.

## The three networks

| Network | Reads | State of its own | Produces | Runs |
| --- | --- | --- | --- | --- |
| Attention | Cognition, STM | None beyond its own percepts, which are part of cognition | One score per operator on the menu; the values of its own percepts | Every round |
| `look` | Cognition, STM | The place of its last look, held by proprioception and read on its rows | The request: `.what` on each lane, `.where` start and end, `.when` | On rows that chose `look` |
| `act` | Cognition, STM | The place of its last stroke, held by motor cortex and read on proprioception's rows | The stroke: which concepts to emit, and `.where` | On rows that chose `act` |

No hidden vector passes from one network to another. They communicate only through cognition and STM, which all three read. Cognition here includes the proprioceptive percepts.

## What is read

### Cognition

The cognitive state is [`CognitiveState`](../../bin/CognitiveState.py). Two of its fields are read:

- **`symbols`**: the current field, the one the operators change.
- **`primed`**: the delayed, decaying trace.

Each is summarised as now: for each lane, the centroid of the lit rows against the codebook and the log of their mass (`RequestRead.given`).

This closes a gap in the code as built. The trunk reads `opened`, the open-attention field of the sentence, and `primed`. It does not read `symbols`. The current field reaches the choice only through a projection of the lit symbols inside the tree key, detached, and never reaches the request.

The open field is no longer an input (ruling 8). What the open look found is in the sensory cortex and reaches cognition as any look's result does.

### The open look

The open look has a path of its own today, in three places in [SentenceAttends.py](../../bin/SentenceAttends.py):

| Place | What the open look does there |
| --- | --- |
| `attend(open=True)` | Returns `open_request`: 1 on the for lane of every concept, 0 on the against lane, no place. The read is not run |
| `mapped_look(open=True)` | Skips `salience`, stamps `[1, 1]` on every occurrence, and reads with `read_look(opening=True)` |
| `_trace(open=True)` | Masks nothing on the way down |

After this change the loop calls `look` with the full request, 1 on both lanes of every concept and no place, and the look runs the ordinary path: `salience`, the filter, `read_look`, and `_trace` with that request. No `open` argument remains.

- [State attention](2026-12-10-open-state-attention.md) already requires that a request of 1 on both lanes of every concept gives `[1, 1]` on every row (its decision 4). The ordinary path under the full request must therefore give what the open branch gives now.
- `open_request` asks `[1, 0]` today. That is correct only because the branch ignores it. Under the filter it would close every against lane, so it becomes `[1, 1]`.
- The open look still takes no round and consults no network: its request is fixed, so `look`'s network is not run for it.
- **Measured, 2026-12-11 (Claude): the ordinary path under the full request does not give what the open branch gives.** Over 377 open looks of `test_loop_of_looks.py` and `test_item17_looks.py`, `Salience.salience` under 1 on both lanes of every concept gave an occurrence activity and a `.state` that each differ from the open branch's by as much as 1: the open look has no field and no map to carry the request down by. Step 2 therefore needs the carry-down to give every occurrence its own activity and `[1, 1]` where there is no map, before the branch can go. Not built.
- **Built, 2026-12-11 (Alec's ruling): the open look is `everything()` on the percepts.** "Move percept activation into the CognitiveState, which is the large tensor that acts as the interface to cognition/activation. It should already have been there, along with all of the symbols." Each occurrence of the sentence has a row of [`CognitiveState`](../../bin/CognitiveState.py) after the binding seats (`percept_slots`, `with_percepts`): its own activity in `opened`, and what attention has lit of it in `symbols`. `everything()` lights every percept at its own activity on both lanes; `nothing()` lights no percept and no concept. `Attends.begin` makes the open look by `mapped_look(..., lit=state.everything().lit_percepts(), opening=True)` with no request, and the concepts are what that reading returns. `open_request` and the `open` argument of `attend`, `mapped_look`, `look` and `_trace` are removed. This replaces the plan above of a full request carried down by `salience`. The state is what a path carries: `LookInputs` holds a `CognitiveState` (with the delimiter context, the place, the observations and the history), and `own`, `current`, `memory`, `observed` and `previous` are read from it. The binding seats and proprioception's record are put on for a round and taken off before it is carried (`CognitiveState.stored`). Every look writes the percept rows (`CognitiveState.light`): each occurrence's activity on the look's `.state`, which is one `[sought, avoided]` pair for the whole look and not one for each occurrence, or on the sought lane alone where the model keeps no `.state`. The trunk reads the rows through `RequestRead.percept_proj`, which starts at zero: for each of the first `PERCEPT_SEATS` (256) occurrences, its own activity and the two lit lanes. Occurrences past 256 are in the state and are not read by the trunk.

### Proprioception

The model has had no sense of its own activity. This spec adds one. [Time, proprioception and implicit raising](2026-12-11-time-proprioception-and-implicit-raising.md#proprioception) adds the now and the state carried on the model to it, and makes it a modality with a range of places of its own (Alec, 2026-12-11). It is the only thing added to the conceptual state from subjective experience (ruling 9).

Proprioception is a set of rows of the first Π that no input feeds. Each holds a presence from 0 to 1, as every percept does. There are two kinds.

| Kind | Rows | Written by | Meaning |
| --- | --- | --- | --- |
| The record of the last round | One for each operator on the menu | The loop, after the round executes | This operator was chosen |
| | 1 | The loop | The chosen operator did not run |
| | 1 | The sensory cortex | Words are left unread |
| | 1 | The sensory buffer | A unit was looked at and is not yet enqueued |
| | 1 | Motor cortex | There is room for a stroke |
| | `WHEN_WIRES` | The clock | The now, in the encoder's code |
| | `2 × WHERE_WIRES` | The loop, from the place last attended | The place of the last look: the where code of its two occupied endpoints |
| | `WHERE_WIRES` | Motor cortex | The place of the last stroke |
| | 2 | The loop, from the look history | The last look found an occurrence; the share of the sentence's looks that have found one |
| Attention's own percepts | `architecture.attentionPercepts` | Attention, with its choice | Learned |

What holds for both kinds:

- **The graph uses them as it will** (ruling 9). Σ reads them as it reads any row of the first Π, concepts may form over them, and activation spreads from those concepts.
- **The three networks also read them directly, one value each.** Passed up through Σ and summarised as a centroid, a handful of values would be lost. The direct read is exact, and what reaches the networks through the graph is in addition to it.
- **`look` and `act` read them as Attention does**, because all three are clients of the network's activation (ruling 10). They read the rows as they stand when the operator runs, so they see what Attention wrote in the same round.
- **They are present without a look.** No request selects them and no occurrence in the sentence's percept bank holds them.
- **They are not part of the sentence.** The open look does not return them, `act` does not write them, and the row's reconstruction is not charged for them.
- **What they cause is charged like anything else.** Because the graph uses them freely, some activity in the field will come from the model's sense of itself and not from the sentence. If that activity leaks into a remembered idea, the idea holds something the sentence did not and the row is charged for it; if it leaks into a stroke, the output loss charges it. No special rule is added. The charge is the pressure that teaches the graph to use proprioception for control and to keep it out of what it says (Alec, 2026-12-11: not a problem).

The record of the last round:

- **What is written is what happened.** The row is lit for the operator that was drawn, not for the scores. Under learned legality a choice that could not run is marked in `choice['failed']`; that lights the did-not-run row beside the operator's own.
- **The writes carry no gradient.** They are observations, as the place of the last look is now.
- **Each round replaces the last.** What Attention needs of older rounds it keeps on its own percepts, or finds in the trace the graph keeps.

The three rows for the state of the loop replace the loop-context flags that cannot be derived from STM. The motor row shows Attention a count that is used for legality today but is not among its inputs.

Attention's own percepts:

| Property | Value |
| --- | --- |
| Count | `architecture.attentionPercepts`. Alec's figure is "maybe 12"; the code's rule is powers of two for constants set by hand, so 16 is proposed |
| Value | The sigmoid of a linear head on Attention's hidden state |
| When written | Every round, with the choice. A round's values replace the last round's |
| Start | The head's weights at zero and its bias at `architecture.requestReadStart`, so the neurons are silent until trained |

- **They are Attention's working memory.** What it wants to know next round and cannot find on cognition or STM, it keeps here.
- **They are a public channel to the chosen operator.** `look` and `act` read what Attention wrote this round. Nothing else passes from Attention to them.
- **The write is not detached.** The head learns from what reads the percepts: within the round, `look` or `act`, through their own losses; in the next round, Attention itself. The record of the last round and the place carry no gradient; this is the one exception ([Learning](#learning)).
- **Both kinds are needed.** Attention writes before the round's operator is drawn, so it cannot record which one ran. The loop's record covers that.

### STM

The view of STM is [`STMChunks.flat_view`](../../bin/Memory.py). Each node gives its intension, evidence, order, activity, and whether it holds an operator or a child. The view gains:

| Addition | Source | Why |
| --- | --- | --- |
| The node's `.where` and `.when` | `STMChunks.WHERE`, `WHEN`; in the view already, not read | The place of what was read. Replaces the Place input for Attention, and gives `act` the places of the things it may write about |
| Which operator made the node | `STMChunks.OPERATOR`; today only whether one did | A node made by `conjunction` and one made by `part` look the same now |
| The node's recency | `STMChunks.RECENCY` | The decaying activation of the chunk |
| Whether the node has been remembered | The per-node flag of [Complex WFFs](2026-12-10-complex-wff-and-fork-retirement.md#the-contract-of-remember) | `remember` leaves STM untouched there, so without the flag a remembered root looks like a fresh one |

Attention's read of pending structure is kept. For each operator on the menu it attends over the nodes by how well each node is what that operator takes (`TreeRead.read_scores`). It is the only read that depends on the operator, and it is part of how Attention reads STM.

Every addition reads what STM already holds. Nothing is stored on STM for Attention's use (ruling 4).

### The shared encoding

The summaries of the two fields, the proprioceptive rows, and the embedding of the STM nodes are read by all three networks. The summaries and the embedding are computed once per round. The proprioceptive rows are read as they stand: Attention reads last round's, and `look` and `act` read them after Attention has written this round's. Each network has its own first layer above them.

The only learned part of the shared encoding is the embedding of an STM node (`stm_node` today). Proposal: it is shared, and one parameter, `architecture.sharedEncodingGradient` (`true` by default), says whether the losses of `look` and `act` train it. With `false` they read it detached and only Attention's credit trains it. The parameter exists because of the cost named under [Learning](#learning).

## Attention

```
h        = relu(first(cognition summaries, proprioceptive rows) + stm_proj(STM embedding))
scores   = op_head · h + op_bias + read_scores(pending structure)
percepts = sigmoid(write · h + write_bias)
```

- `first`, `stm_proj`, `op_head`, `op_bias`, `write` and `write_bias` are Attention's own (`AttentionNetwork`). The proprioceptive rows and the reserved tail seats enter through projections of their own, `proprio_proj` and `tail_proj`, which start at zero.
- Legality and sampling are unchanged ([`ComposeRounds.choose`](../../bin/Attention.py)).
- Nothing is added to `h` after the trunk.
- `architecture.attentionWidth` sizes `h`, starting at 64. `architecture.requestReadWidth` goes on sizing `look` and `act`.

## `look`

`look` is the present request reader, owned by the operator.

- **Reads**: the shared encoding. The place of its own last look (the `.where` code of the two occupied endpoints) and the `.when` band of the present are rows of proprioception's record ([`Proprioception.rows`](../../bin/Proprioception.py): `where`, `now`), which it reads through its projection of those rows; it has no input of its own for the place. It alone reads the percept rows of the state.
- **Layers**: its own first layer, and the request layers that exist now: `ask` and `ask_against` with their biases, `where`, `where_end`, `when`. The rule that turns the request into a selection of percepts is that of [State attention](2026-12-10-open-state-attention.md), unchanged.
- **Runs**: only on rows that chose `look`, or a fragment operator, which also makes a look.

## `act`

`act` is the present [`MotorNetwork`](../../bin/MotorCortex.py), with two changes.

- **It reads STM.** It gains a projection of the shared STM embedding, starting at zero so that the stroke is unchanged until the projection is trained.
- **It has no input of its own for a place** (`where_in_proj` is gone). The place of its own last stroke, which motor cortex holds with each stroke, and the place of the last look are rows of proprioception's record (`stroke`, `where`), read through `act`'s projection of those rows beside the cursor. The places of what was read reach it through the STM nodes.
- **It reads the shared encoding and has no encoder of its own**: its first layer stands over the fields' summaries, the tail seats, proprioception's rows and the STM embedding.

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
| Tree key | `round_key`; `AttentionNetwork.tree_proj`. `OperationSelectionLayer.tree_read`, `_read_tree`, `symbol_projection` and `symbol_out` stay: the thought phase after the looks reads them, and no round of the loop does | The trunk's read of `symbols` and of STM |
| Loop context | The six flags built in `_choose_round`; `loop_proj`, `loop_context_proj`, `LOOP_CONTEXT_DIM` | STM depth, and the three rows for the state of the loop |
| Place, as an input to Attention | `place_state` in `encode_round` | The `.where` and `.when` of the STM nodes; the place itself is `look`'s |
| Words left, as an input | `found` | The words-left row |
| The open field, as an input | `cognitive_state.opened` in `RequestRead.encode_cognitive_state` | Nothing. It is a look's result in the sensory cortex |
| The open look's request | `open_request`, and the `open` argument of `attend`, `mapped_look`, `look` and `_trace` | `everything()` on the percepts (`mapped_look(lit=...)`) |
| The match of the request's `.where` against operator places | `op_where_scale`, `WhereRegistry.operation_where_codes` | `op_head` alone |
| The second scorer | `OperationSelectionLayer.menu_scores` for the loop's round, with `attention_proj` | `AttentionNetwork` is the one scorer of a round |
| The delimiter context | `delimiter_binding`, `delimiter_effect`, `read_delimiter`; `delimiter_context` in `LookInputs`, `choose_look`, `dispatch_scores` and [ReadingMemory.py](../../bin/ReadingMemory.py) | Nothing (ruling 11) |
| Delimiter suppression on look and concept naming | `is_delim` guard on `next_field` and `stands` unit exclusion in [SentenceAttends.py](../../bin/SentenceAttends.py); delimiter blanking in `read_units` ([WordConceptPool.py](../../bin/WordConceptPool.py)) and `_autobind_property_concepts` ([Spaces.py](../../bin/Spaces.py)) | Delimiters return percepts and update the field like any other look (ruling 11) |
| `architecture.separateChooser` | [model.xml](../../data/model.xml), [model.xsd](../../data/model.xsd), nine test files | Nothing. The choice and the request no longer share a trunk |
| The request as an output of Attention | `AttentionNetwork.sensory_request`, `step` | `look` forms it |

The delimiter context is a learned vector. When a look lands on a delimiter, the delimiter's byte selects the vector, which is added to the tree key and stays there until the next delimiter replaces it. It is a route from the input to the choice that bypasses cognition, and it is removed outright (ruling 11).

Today a look that lands on a delimiter leaves the field unchanged (`next_field` in [SentenceAttends.py](../../bin/SentenceAttends.py)), excludes it as a unit (`stands` in `_look_and_spread_core`), and blanks it from naming a concept (`read_units` in [WordConceptPool.py](../../bin/WordConceptPool.py) and `_autobind_property_concepts` in [Spaces.py](../../bin/Spaces.py)). The context was the only route by which a delimiter reached anything. Delimiters must return percepts just like anything else: when a look lands on a delimiter, it returns the delimiter's percepts into the sensory buffer and changes the field as any other look does.

With the unit exclusion gone the loop pushes a delimiter as it pushes any unit, so the mixing grammar's leaf mask in the native byte presentation counts a delimiter as a leaf (`BaseModel._stage_mixing_grammar_leaf_mask`); otherwise a pushed delimiter has no place among the leaves the reading is evaluated over ([Extension.py](../../bin/Extension.py), `reading`).

Removed parts leave no legacy path and no test. Checkpoints made before this change do not load into the three networks.

## Learning

| Network | Learns from |
| --- | --- |
| Attention | The credit of the sampled choice (`SentenceCredit.score_function`). Its write head learns from the losses of `look` and `act` within the round, and from its own credit one round later |
| `look` | The losses that flow through the request, as now |
| `act` | The losses on the output, as now |

One cost is accepted in part. Today the choice is scored from a trunk that the request's gradient shapes. After the split the choice itself learns only from sampled credit, which is slower. Two paths return a dense signal to Attention's trunk: its write head, which `look` and `act` train within the round, and the shared STM embedding under `sharedEncodingGradient`. Whether that is enough is to be measured in step 6.

Attention's percepts are the first values the networks carry from one round to the next with their gradient attached. Whether the compiled loop allows that is not examined ([Not examined](#not-examined)). If it does not, the write head still learns within the round, through `look` and `act`, but nothing teaches it to keep a value for a later round.

## Order of work

Each step leaves the suite passing, with no fixed seed, no skipped test and no loosened tolerance.

1. **Rename.** `attend` becomes `look` on the menu and in every document. No behaviour changes.
2. **The open look is `everything()` on the percepts** (built; [The open look](#the-open-look)). The plan of a full request carried down by the ordinary path is withdrawn. Alec, 2026-12-11: "concepts give positive and negative weight to percepts, so a full conceptual field will not necessarily give full illumination to the full perceptual field." The open look therefore lights the percepts themselves and keeps its `lit` path in `mapped_look` and the `opening` read (present evidence only).
3. **Write the record of the last round.** The loop writes its rows and nothing reads them: no network, and Σ has no weight from them yet. Behaviour is unchanged; the tests check what is written.
4. **Give Attention its trunk and its percepts** (built; [Attention](../Attention.md)). It reads the shared encoding, scores with `op_head` and the pending-structure read, and writes its percepts. Everything else under [What goes](#what-goes) is removed with its tests — including the delimiter context and delimiter look suppression, so a look on a delimiter returns its percepts and updates the field like any other look.
5. **Give `look` and `act` theirs** (built). The request layers move to `look`, which runs only on rows that chose it. `act` reads STM and its own last place.
6. **Measure.** Against the run before step 4, on the same corpus and budget: the rate of choices that fail under learned legality, and the Item 1.1 learning gates. Report both runs.

## Acceptance checks

1. Attention's forward takes the cognitive state and the STM state and nothing else. Built: `test_1_attentions_forward_takes_the_cognitive_state_and_the_stm_state_and_nothing_else` in [test_attention_look_act.py](../../test/test_attention_look_act.py).
2. With the inputs held, changing any parameter of `look` or `act` leaves Attention's scores unchanged, and changing any parameter of Attention's own layers leaves the request and the stroke unchanged. Built: `test_2_no_networks_parameters_reach_anothers_output` in [test_attention_look_act.py](../../test/test_attention_look_act.py).
3. After a round, the row of the operator that was drawn is lit and no other operator's row is. After a choice that failed, the did-not-run row is lit as well.
4. With a weight from a proprioceptive row to a concept of order zero, lighting the row changes that concept's pile on the next read up.
5. Two rounds of `act` in a row give Attention different inputs on the second round than on the first. Built: `test_5_two_rounds_of_act_in_a_row_give_attention_different_inputs_on_the_second` in [test_attention_look_act.py](../../test/test_attention_look_act.py).
6. The percepts Attention writes in one round are the values it reads in the next, exactly, and the values `look` and `act` read in the same round. With the write head at its start they are silent, and the scores equal those of a network without them. Built: `test_6_attentions_percepts_are_read_the_next_round_and_by_look_and_act_in_the_same` and `test_6_the_percepts_start_silent_and_change_no_score` in [test_attention_look_act.py](../../test/test_attention_look_act.py).
7. Each row for the state of the loop matches its source in every round: words left, a unit in the buffer, room in motor cortex.
8. The request is computed only for rows that chose `look` or a fragment operator. Built: `test_8_the_request_is_formed_only_for_the_rows_that_look` in [test_attention_look_act.py](../../test/test_attention_look_act.py).
9. `act`'s stroke is unchanged by STM while its STM projection is zero, and changes with STM once the projection is not zero. Built: `test_9_acts_stroke_reads_stm_once_its_projection_is_not_zero` in [test_attention_look_act.py](../../test/test_attention_look_act.py).
10. `act`'s stroke reads the place of the last look, and the place of its own last stroke, only on proprioception's rows: equal records give equal strokes; a record that differs on the `where` rows alone changes the stroke once `act`'s projection of the rows is not zero, and cannot while it is at its zero start. Built: `test_10_acts_stroke_reads_the_last_place_only_on_proprioceptions_rows` in [test_attention_look_act.py](../../test/test_attention_look_act.py).
11. No source file, configuration file or schema names `separateChooser`, `tree_key`, `loop_context`, `place_state`, `delimiter_context` or `read_delimiter`. Built: `test_11_no_source_configuration_or_schema_names_what_was_removed` in [test_attention_look_act.py](../../test/test_attention_look_act.py).
12. A loss on one round's scores gives a gradient on the write head through the percepts written the round before, and a loss on a look's request gives one through the percepts written in the same round. Built: `test_12_a_loss_on_the_scores_and_on_the_request_reaches_the_write_head` in [test_attention_look_act.py](../../test/test_attention_look_act.py).
13. Withdrawn with step 2's first plan: a full conceptual request need not light the whole perceptual field. Measured again on 2026-12-11 over three sentences, a request of `[1, 1]` and one of `[1, 0]` on every concept each lit only the occurrences a nominated row reads (2 of 23, 2 of 11, 2 of 18).
14. `open_request` does not exist, and `attend`, `look` and `_trace` take no `open` argument (built). `mapped_look(lit=...)` and the `opening` argument of `read_look` and `bound_content` stay: they are the open look.
15. The proprioceptive rows are absent from what the open look returns, from every request's selection, and from the stroke.
16. A look that lands on a delimiter returns its percepts (into the sensory buffer and returned percepts) and changes the field just like a look on any other input. Built: `test_16_a_look_that_lands_on_a_delimiter_returns_its_percepts_and_changes_the_field` in [test_attention_look_act.py](../../test/test_attention_look_act.py).
17. Step 6's two runs are recorded in [Testing](../Testing.md).

## Documents to change when this is built

- [Attention](../Attention.md) is rewritten. It is already out of date: it says the request asks 0 on the against lane, and that `remember` clears STM. The rewrite carries the note on reconstruction from [Proprioception](#proprioception).
- [ModelLoop](../ModelLoop.md): the Attention section, and `attend` throughout.
- [Glossary](../Glossary.md): Attention network, Request, and a new entry for `look`.
- [Operator catalogue](../OperatorCatalogue.md): `attend` becomes `look`.
- [State attention](2026-12-10-open-state-attention.md) and [Complex WFFs](2026-12-10-complex-wff-and-fork-retirement.md): the names. The latter also says the attention network reads the residual field after each `remember`. Under rulings 2 and 8 it does not: the residual remains what the row is charged on, and is not an input. If Attention needs to track what is still unexplained, it has its own percepts to do so.

## Open questions

None at this date. Three were raised and settled on 2026-12-11: the delimiter context is removed (ruling 11), Attention has a width of its own (ruling 12), and reconstruction needs no special rule ([Proprioception](#proprioception)).

## Not examined

- The rest of the handling of delimiters: the `Delimiter1` to `Delimiter8` operators of [the grammar](../../data/complete.grammar), and the remaining non-look uses of `state.delimiters` ([AttentionLesson.py](../../bin/AttentionLesson.py), [FragmentRead.py](../../bin/FragmentRead.py), [cut_lesson.py](../../bin/cut_lesson.py)). Ruling 11 removes the delimiter context and requires delimiter looks to return percepts and update the field like any other look; whether these grammar/lesson hooks stay is not settled here.
- The generate walk and the thought phase score their choices on the same chooser table as the loop (`generate_logits`). This spec covers the round's choice in the compose loop only.
- Which optimizer group owns each module after the split, and whether a shared STM embedding can belong to one group while three losses reach it.
- Departures. [Complex WFFs](2026-12-10-complex-wff-and-fork-retirement.md#credit-without-the-fork) changes how a sampled choice is credited; this spec assumes its outcome and adds nothing to it.
- The cost of the proprioceptive rows in the compiled loop, where the widths of the percept layer and of the cognitive state are fixed.
- What `.state` a proprioceptive percept carries. It is never looked at, so no look writes one.
- Whether the compiled loop can carry a value from one round to the next with its gradient attached.
- How rows of the first Π are reserved for proprioception, and how values written to them enter the percept layer without a look.
- What `read_look(opening=True)` and `owner._open_read()` do that an ordinary look does not. Acceptance check 13 is the guard.
- Whether a request with no place selects every place on the ordinary path, as the open look needs.

## Review note (`6a84898ab0`, 2026-12-12)

Code review of `6277bc299a`–`6a84898ab0` surfaced five concrete items queued under **C1–C2** in [todo](../../todo.md):

1. **R1 (built):** the count of Attention's own percepts is the width of its write head (`AttentionNetwork.own`), read from `architecture.attentionPercepts` when the network is built; `Proprioception` reads no configuration at import, and `seated` takes the count from the percepts it is handed.
2. **R2 (`bin/Salience.py:266,431`):** **Settled (Alec, 2026-12-12):** change `events` admission from `occ_state.amax(-1)` to the unclamped **mean** of the two lanes (`occ_state.mean(-1)`), update [State attention](2026-12-10-open-state-attention.md) / [ModelLoop](../ModelLoop.md#state) and pinned tests, and verify `against`-lane signs in `sigma.back_rows`.
3. **R3 (built):** `act` reads the shared `Encoded` (fields, tail seats, proprioception, STM) and has no encoder of its own; `Encoded` names who reads each part, and the percept rows are read by `look` alone; a state with more occurrences than `SharedEncoding.percept_seats` is refused, not cut short. `shared_encoding` is stepped by the `attention` optimizer group alone, and since the backward takes every objective's gradient on every parameter, the compose lesson through Attention and the output loss through `act` train its STM embedding under `sharedEncodingGradient` ([Attention](../Attention.md#optimizer-ownership)).
4. **R4 (built):** the place of the last look, the place of the last stroke and the look history are rows of proprioception's record, which `act` reads through `encoded.proprio`; acceptance check 10 states that contract.
5. **R5 (Delimiter-as-STM-leaf ripple):** **Settled (Alec, 2026-12-12):** confirmed as built in `6a84898ab0` (`BaseModel._stage_mixing_grammar_leaf_mask` treats native byte delimiters as STM stack leaves in addition to returning delimiter percepts); update the four old delimiter/surface tests that assumed delimiters stay off STM.
