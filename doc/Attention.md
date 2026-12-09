# Attention Network

[AttentionNetwork](../bin/AttentionNetwork.py) unifies sensory attention ([RequestRead](../bin/RequestRead.py)) and single-dispatch menu selection ([WhereRegistry](../bin/WhereRegistry.py) + [OperationSelectionLayer](../bin/Language.py)) into one shared Attention MLP evaluated once per round in [Attends._choose_round](../bin/SentenceAttends.py).

## Overview

Each focused round runs `encode_round(...)` **once** over cognition (`CognitiveState`), location state, short-term memory (`STM`), and medium-term memory (`MTM`: both remembered multi-`.state` parses and active `ObjectStore` identities) to produce a shared hidden state `h [B, width]`:

1. **Menu single-dispatch (`dispatch_scores`):** Projects `h` (plus tree root key and loop context) onto the subjective `+z` `.where` axis (`WhereRegistry.operation_where_codes`), adds the linear operator head (`op_head`, `op_bias`) and associative `TreeRead.read_scores`, and selects the round's single operation (`attend`, `enqueue`, rule, `remember`, `act`, `done`, etc.). Attending to an operation's subjective `.where` coordinate selects its execution.
2. **Sensory field request (`sensory_request`):** When `attend` runs, the exact same `h` emits the sensory query over normalized codebook inner products and `.where` / `.when` bands without a second trunk pass.

## Inputs to Attention

### 1. Trunk inputs (`AttentionNetwork.encode_round`)

| Input | Shape | Source & Representation | Trunk Weights |
| --- | --- | --- | --- |
| `cognitive_state.opened` | `[B, V, 2]` | Current symbolic `CognitiveState` open/present activation over `V` rows (for, against); compressed to normalized codebook centroids + `log1p` masses `[B, 2 * concept_dim + 2]`. | `request_read.first` |
| `cognitive_state.primed` | `[B, V, 2]` | Delayed priming trace activation over `V` rows; compressed to normalized centroids + `log1p` masses `[B, 2 * concept_dim + 2]`. | `request_read.first` |
| `found` | `[B]` (`bool`) | Whether unread words remain in the sentence (`words_left`); concatenated as `[B, 1]`. | `request_read.first` |
| `place_state` | `[B, 2*WHERE_WIRES + WHEN_WIRES]` | Last attended `.where` start, `.where` extent, and `.when` quadrature band (`ObservationState.request_state`). | `request_read.state_weight` |
| `stack` (STM) | `STMChunks.flat_view` (`[B, K, d_model + 7]`) | Compacted held STM tree nodes (`K = 2 * stmCapacity`: `intension`, `valid`, `evidence`, normalized `order`, `activity`, `has_op`, `has_child`) plus normalized vine depth (`depth / stmCapacity`). | `request_read.stm_node`, `request_read.stm_proj` |
| `mtm_state` (MTM `.state` parses) | `[B, maxStates, d_model + 5]`, `[B, 1]` | `MTMRememberedBuffer.attention_features` over remembered STM trees (up to `maxStates`, default `4`): root/mean `intension`, `slot_valid`, `.state` quadrature code, normalized depth, mean evidence, and `state_index / maxStates`. | `attention_network.mtm_slot`, `attention_network.mtm_proj` |
| `mtm_objects` (MTM `ObjectStore`) | `[B, d_model + 3]` | `ObjectStore.attention_summary` over active tracked identities: activity-weighted `profile` centroid, occupancy fraction (`valid / capacity`), mean normalized timeline length, and mean activity. | `attention_network.mtm_obj_proj` |

All MTM projection heads (`mtm_proj`, `mtm_obj_proj`) initialize to zero weights so `encode_round` preserves bit-for-bit parity before MTM training and maintains clean checkpoint migration.

### 2. Dispatch head inputs (`AttentionNetwork.dispatch_scores`)

| Input | Shape | Role |
| --- | --- | --- |
| `h` | `[B, width]` | Shared trunk output (`h.detach()` when `separateChooser=true`, live `h` otherwise). |
| `tree_key` + `delimiter_context` | `[B, d_model]` | Active STM vine root summary (`TreeRead.round_key`) summed with any recent delimiter context (`tree_proj`). |
| `loop_context` | `[B, 6]` | Normalized depth, room, pending unit, and root flags (`loop_proj`). |
| `prefix` & `_menu_seats` | `TreeRead.node_rows` | Pending STM operator/argument structure for associative `TreeRead.read_scores`. |

## Outputs from Attention

| Output | Shape | Consumer & Semantics |
| --- | --- | --- |
| `h` | `[B, width]` | Reused by both heads within the same round. |
| `dispatch_scores` | `[B, R]` | Unmasked log-probabilities/scores over all `R` menu operations: `F.linear(rr.where(h_op), where_codes) * op_where_scale + op_head(h_op) + op_bias + TreeRead.read_scores`. Passed to `ComposeRounds.choose` after legality masking (`tree_open`, `rules`, `push_open`, `done_open`). |
| `sensory_request` | `[V + 2*WHERE_WIRES + WHEN_WIRES, B, 2]` | Sensory cortex query: `ask` (`sigmoid(normalized_inner_product + ask_bias)` on `for`, `0` on `against`), plus `.where` start, `.where` end, and `.when` bands for `mapped_look` when `attend` is chosen. |

## Optimizer Ownership & Exploratory Mode

- **Ownership (`BaseModel.objective_parameter_groups`):** Trunk encoders (`request_read.*`, `attention_network.mtm_slot`, `attention_network.mtm_proj`, `attention_network.mtm_obj_proj`) belong to the **`attention`** group. Operation dispatch parameters (`tree_proj`, `loop_proj`, `op_head`, `op_bias`, `op_where_scale`) belong to **`compose_policy` / `reconstruction`**, with zero cross-group gradient conflicts under both `separateChooser=false` and `separateChooser=true`.
- **Single-pass exploratory mode:** When Attention uses `remember()` during the loop to snapshot alternative `.state` parses into MTM (`MTMRememberedBuffer`), downstream scoring (`BaseModel._run_sentence_word_bricks`) materializes and evaluates those MTM parses in **single-pass exploratory mode** (without re-running multiple outer `compose()` loops) and `MediumTermMemory.flush_remembered_to_ltm` commits **only the single winning parse per stream** to `LTM0`.
