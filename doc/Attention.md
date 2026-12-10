# Attention Network

[AttentionNetwork](../bin/AttentionNetwork.py) unifies sensory attention ([RequestRead](../bin/RequestRead.py)) and single-dispatch menu selection ([WhereRegistry](../bin/WhereRegistry.py) + [OperationSelectionLayer](../bin/Language.py)) into one shared Attention MLP evaluated once per round in [Attends._choose_round](../bin/SentenceAttends.py).

## Overview

Each focused round runs `encode_round(...)` **once** over cognition (`CognitiveState`, including reserved tail seats for temporary `bind()` `Sigma` and `dequeue()` `Pi` pools), location state, and decaying short-term memory (`STM`) to produce a shared hidden state `h [B, width]`:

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
| `cognitive_state.bind_slice`, `compile_slice` | `[B, bind_slots + compile_slots, 2]` | Active temporary `Sigma` (`bind()`) and `Pi` (`dequeue()`) pool activations pooled into `[B, 8]` (mean & max per slice) from reserved `CognitiveState` tail seats (`MTMRememberedBuffer`, `ObjectStore`, and `mtm_*` projections are retired). | `request_read.tail_proj` |

`request_read.tail_proj` initializes to zero weights so `encode_round` preserves bit-for-bit parity before reserved-tail training and maintains clean checkpoint migration. Legacy `attention_network.mtm_*` keys are ignored cleanly in `AttentionNetwork._load_from_state_dict`.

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

## Optimizer Ownership & Direct LTM Remember

- **Ownership (`BaseModel.objective_parameter_groups`):** Trunk encoders (`request_read.*`, including `request_read.tail_proj`) belong to the **`attention`** group. Operation dispatch parameters (`tree_proj`, `loop_proj`, `op_head`, `op_bias`, `op_where_scale`) belong to **`compose_policy` / `reconstruction`**, with zero cross-group gradient conflicts under both `separateChooser=false` and `separateChooser=true`.
- **Direct LTM `remember()`:** When Attention invokes `remember()` during the compose loop, the head idea is charged a differentiable conceptual-field reconstruction loss (`memory.remember_reconstruction`), cleared from STM, and committed directly to `LTM0` on sentence close. It takes no account of `.state`, requires only a root, and an idea already kept at the same address is not written twice.
