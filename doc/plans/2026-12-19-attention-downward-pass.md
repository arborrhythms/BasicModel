# Attention Downward-Pass Integration

**Status:** Specification (2026-12-19). Opt-in behind `architecture.attentionDownward` (default `false`). Zero extra graph pumps and zero new `nn.Linear` layers.

## 1. Motivation and Current Gap

In the single-pump loop ([SentenceAttends.py](../../bin/SentenceAttends.py)), each round runs one bottom-up ascent (`_pump_up`) followed by one top-down descent (`self.model.reverse(command)`). `AttentionNetwork` reads the ascended graph, live STM roots, and proprioception, then writes 64 proprioceptive percepts (`Attention.percepts`) and chooses an operator plus motor `act`.

However, `GraphPump.Descent` runs `self.model.reverse(command)` (`SS → CS → PS`) directly on the post-ascent `inputs.current` (plus any grammar seed from `GraphTree.attach`, `WffCompiler` idea under `parallelWff`, or explicit `visualize`/`extend` STM root). Attention's own top-down conceptual emphasis never activates the graph before that downward traversal, so it cannot meet bottom-up percepts at `PS` inside `GraphPump.gate` and `SensoryCortex.select`.

`GraphPump.attend` ([GraphPump.py](../../bin/GraphPump.py)) already states the intended contract — *"A highlight adds evidence. The ordinary reverse supplies its sensory effect."* — and currently only `GraphTree.attach` calls it.

## 2. Design

### 2.1 Top-down emphasis head (Sigma/Pi, silent at init)

- Add an opt-in Sigma/Pi head on `AttentionNetwork` using `sigma_pi_stack` (gated by `architecture.attentionDownward`, default `false`).
- Input: Attention's hidden state `h` (`[B, width]`).
- Output: paired conceptual emphasis `[B, S_live, 2]` over the live/admitted conceptual seats (bounded by occupied seats, never dense `nVectors`).
- Initialize the head silent using `architecture.requestReadStart` (matching `AttentionNetwork.percepts` / `write_start`) so an untrained model reproduces existing opening reconstruction and `age 1.00` echo behavior.
- Respect `columnNormalizedSigmaPi` mass caps when combining emphasis with the active field.

### 2.2 Hook point inside `SentenceAttends._body_step`

Insert immediately after `_choose_round`, `GraphPump.act`, `GraphTree.attach`, `GraphPump.enqueue`, and optional `GraphPump.apply` (`parallelWff`), and immediately **before** `self.model.reverse(command)`:

```text
inputs.current (post-ascent + attach/enqueue/apply edits)
   └─► GraphPump.attend(current, emphasis, issuing, owner=s.owner, combine="add")
          │  (masked to issuing lanes; yields to explicit visualize/extend STM roots in GraphPump.intent)
          ▼
   command.inputs.current  ──►  self.model.reverse(command)   [single SS → CS → PS pass]
                                   │
                                   ▼
                           (expected at PS, focus) for tick t+1
                           ├─► SensoryCortex.select (occurrence demand)
                           └─► GraphPump.gate       (bottom-up contact at Order 0)
```

- Never mutate `committed_inputs` (motor `act` and local-learning receipts stay anchored to the pre-edit round snapshot).
- Do not add a second ascent or descent. Attention rides the **single downward traversal** already executing every round.
- Explicit `visualize` / `extend` STM roots in `GraphPump.intent` retain priority over Attention's additive highlight.

### 2.3 Reconstruction hygiene

`GraphPump.manifest` appends `order_zero` local-learning receipts comparing upward observed sensory input against downward decoded `expected`. Transient top-down Attention highlights must **not** corrupt `order_zero` `Sigma` weights as if they were missing observations:

- Gate `order_zero` reconstruction receipts on the pre-attend field (or separate the attended `expected` carried to tick `t+1` from the observed-input reconstruction check).
- Keep the existing single-pump boundary: one `order_zero` receipt per round, zero extra inverses.

### 2.4 Local credit assignment (`noBackprop=true` + `sigmaPiCostCritic`)

Mirror `Attention.write`'s proprioceptive credit in [LocalLearning.py](../../bin/LocalLearning.py) (`cost_credit`):

- Route next-round `CostTape` input credit `dx[t+1]` on `encoded.fields`, masked by `linked = active[t+1] & active[t] & (episode[t+1] == episode[t])` so credit never crosses lane rollovers.
- Return credit through the emphasis head's Sigma/Pi inverse (no upstream autograd backprop, zero host reads).
- Optionally include a local contact reward term when downward attended `expected` meets bottom-up sensory evidence at `PS` on tick `t+1`.

## 3. Invariants and Acceptance Gates

1. **One pump per round:** strictly 1 ascent + 1 descent per tick; zero extra graph pumps.
2. **Host-read & solve budgets:** `0/0/0` producer reads, `0/0/0` direct/iterative/native solves and decompositions, `0` post-init Jacobi calls on `probe_brick_host_boundary.py --tree-pump`.
3. **Compiler & throughput (`ArborStudio.local`, `MPS bf16`, `B=48 S=4`):** `0` steady Dynamo graphs in `make bench_graph`; overhead `< 3%` in `words/s` relative to baseline.
4. **Silent-init non-interference:** fresh `MM_early.xml` `Teacher.py --gate --single-pump --epochs 2 --min-age 1.00` reload-certifies `age 1.00` (`8/8`, `8/8`, `19/19`, `10/11`).
5. **Behavioral tests:**
   - **Competing percepts (`SensoryCortex` > 64 occurrences):** Attention's top-down concept highlight steers `SensoryCortex.select` and `GraphPump.gate` onto the target occurrence on tick `t+1` without a spatial override.
   - **Free multi-word reading:** evaluate on `data/XOR_grammar.xml` / `test/test_reading_pretraining.py` to check whether top-down guidance improves sequential fixation and enqueue order.
