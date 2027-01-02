# The Model Loop (Specification)

The three cortices are Sensory and Attention at opposite ends of the stable
graph, and Motor at output. CognitiveState carries activation across them.
At Summit both graph cortices are ready. Attention reads the current graph
and temporal history and writes opaque motor values, location and pressure.

Normative contract for one BasicModel cognitive step, its attention/control policy, and its operator inventory. Mathematical definitions live in [FormalSpec.md](FormalSpec.md). Default configuration (`data/model.xml`):

| Switch | Default | Role |
| --- | --- | --- |
| `architecture.singlePump` | `true` | One matched ascent + descent pump per cognitive tick ([plan](plans/2026-12-16-single-pump-cognition.md)). |
| `architecture.columnNormalizedSigmaPi` | `true` | Per-column L1 edge budget (`op.unknown` remainder) and order-boundary activation cap. |
| `architecture.sensoryCortex` | `64` | Bounded located occurrences presented by value per lane per text pump. |
| `architecture.activationPlacement` | `false` | Opt-in focused placement (`PumpPlacement`) and overlapping higher-order `Sigma` edges. |
| `architecture.parallelWff` | `false` | Opt-in parallel WFF compilation (`GraphPump.apply`, `wffAssignments=8`). |
| `architecture.attentionDownward` | `true` | Inject compact projected Attention emphasis via `GraphPump.attend` before `reverse` ([spec](plans/2026-12-19-attention-downward-pass.md)). |
| `training.roundsPerCommit` | `0` | Opt-in admission cutoff with native scan or sequential tensor regions (`ContinuousBrick`). |

![Single-pump cognitive round sequence and timing](diagrams/single_pump_round.svg)

## 1. State Space & Terms

| Symbol | Store / Module | Domain / Contract |
| --- | --- | --- |
| `PS` | `BasicPercepts` / `SensoryCortex` | Located occurrences: `.what`, `.where[2]` (`[start, end]`), `.when`, `.state`. Cap `64` active seats/lane. |
| `CS` | `ConceptualSpace` / `SparseGraph` | Stacked ramsified orders `[V, B, 2]` (paired `(for, against)` lanes). `Pi` stays at order `k`; `Sigma` maps `k → k+1`. |
| `SS` | `SymbolSpace` | Named/indexed symbols over `CS`; owns `<compose>`, `<generate>`, and `<thought>` grammars. |
| `STM` | `CognitiveState` | `trace[B,8,V,2]` and `focus[B,8,H,D+1]`, newest first |
| `MTM` | `BindSymbolLinks`, `ReferenceLedger` | Reference-counted multi-sentence bindings |
| `LTM` | `LongTermMemory` (`Ideas`, `Relations`) | Durable episodic/relational store. Forgetting runs **only** in Sleep. |
| `Motor` | `MotorCortex` | Accumulated output strokes (`canvas`); emits feedback `(where, strength)` on next ascent. |
| `Proprio` | `Proprioception` | Previous-round record (last op, ran flag, words left, pending unit, motor room, clock, last stroke's `.where`, canvas fill), the focus idea of the last pump, and sixteen two-lane rows of the model's own that the descent writes and `primingDecay` fades. |

**Core terms:** *Percept* = primitive sensory observation (`PS`); *Concept* = higher-order `Sigma`/`Pi` node (`CS`); *Symbol* = word/token tying percepts to concepts (`SS`); *Order* = height in the conceptual ladder; *Tick* = one pump round; *Brick* = packed batch interval ending at one atomic commit barrier.

## 2. The Loop

### One Open Attention Round

Executed once per sentence at admission (`open_look`, `SensoryCortex.index_input`):

1. Evaluate the entire input **without** an attention mask; build the indexed text bank (`what`, `span`, `source_token`, `tick`, frozen `Pi` match factors).
2. Produce the opening conceptual field and opening `order_zero` reconstruction basis (`_pump_bottom`).
3. **Invariants:** no concept promotion, no forgetting, and no attention highlight during opening. Subsequent focused rounds read from the indexed bank without recomputing the full opening.

### Multiple Focussed Attention Rounds

The compiled round exposes independent work from the same incoming state.
`prepare_recall` searches the frozen bank and proposes a residency change
while the sensory and grammar paths compute their inputs to the chooser.
Only selected lanes with a hit commit the change. Summit prepares the motor
query and displacement from its hidden state independently of the grammar
choice. The canvas still waits for pressure and lane permission. These
dependencies allow the backend to schedule work within a tick. The next
tick always consumes the committed state.

Default single-pump transition on tick `t` (device-resident, `0/0/0` host producer reads inside the brick):

1. **Ascent (`_pump_up`):** select `≤ 64` live occurrences (`SensoryCortex.select`, gated by `expected` from tick `t-1`); evaluate `concept[k] → Pi[k] → symbol[k] → Sigma[k] → concept[k+1]` with `K=8` established fan-in + order-boundary normalization; restore page; publish `symbols`. Optional: `PumpPlacement.observe(symbols, active)`.
2. **Attention & Proposal:** `select_concept` picks the peak eligible concept; `GraphPump.propose` forms the provisional leaf; `_choose_round` reads the paired history and proprioception (`SharedEncoding.pump_fields` / `CognitiveState.attention_features`) and runs `OperatorCritic` + policy sampling, settling the preceding decision and recording the new one in `OnlineCredit`.
3. **Action & Edits:**
   - `GraphPump.act`: commits stroke to `MotorCortex` from pre-edit snapshot `committed_inputs`.
   - `GraphTree.attach` updates grammar provenance.
   - `GraphPump.concentrate` writes one pair at the lane’s circular cursor and caches the new extension. Only slot zero descends. Earlier slots keep their materialized activations.
   - Optional (`parallelWff`): `GraphPump.apply` runs cached `understand(node)` projection.
4. **Attention Emphasis (`attentionDownward=true`):** inject compact projected top-down highlight via `GraphPump.highlight` / `GraphPump.attend` before descent ([spec](plans/2026-12-19-attention-downward-pass.md)). Explicit `visualize`/`extend` roots take priority.
5. **Single Descent (`model.reverse`):** `GraphPump.intent` (`SS → CS → PS`; yields to the cached `visualize`/`extend` field) → `Salience.above` → `GraphPump.manifest` emits `(expected, focus)` for tick `t+1` and appends one `order_zero` local-learning receipt anchored to observed input.
6. **Rollover & Register:** reset closed lanes, seal completed motor canvas, update `rounds` and `Pump` state via `GraphPump.register`.

**Brick-end barrier (once per brick):** `LocalLearning.commit()` + optional `PumpPlacement.stage()` + `SparseGraph.adopt()` run through one async `BreakPacket` (`~33–37 KB`, `~0.03 ms` wait+decode); any non-finite or invalid check rejects the entire brick atomically.

**ArborStudio `B=48 S=4` timing reference** (`doc/Testing.md`, synchronized diagnostic, `48.70 ms/rd` instrumented; `110–115 words/s` uninstrumented steady, `0` steady graphs, `~97%` GPU): ascent `17.89 ms` (gather `2.19`, narrow `13.39`, restore `2.37`, symbols `0.41`), Attention `6.46 ms` (select `1.43`, propose `0.40`, choose `4.64`, critic `0.30`), `act` `0.15` off / `1.76` on, enqueue `3.72 ms`, grammar/tree `3.60 ms`, reverse & intent `9.07 ms`.

#### Expected STM traversal for comprehension

Comprehension descends top-down from the newest cached extension while bottom-up percepts ascend through `PS`. `apply` presents one reference to the current operation; `cognize` advances recurrent `CS`/`SS` state by one tick (a pair of operand presentations may share a tick).

### Thought within focused attention

Grammar and thought share **one** masked menu over the paired ring and grammar frontier and one round budget (`attentionBudget`). Thought executes through the same pump — never as a separate post-close loop over a finished field.

## Registered rounds

The multi-way schedules (`synchronousRounds`, `pipelinedRounds`, `laggedRounds`) were removed on 2026-12-21 with their registered commands and round checkpoint; the [single pump](Attention.md#execution-schedules) is the only loop. A file that sets `pipelinedRounds` or `laggedRounds` to true is refused; one that sets them false loads as before.

- **`blink`:** clears selected sensory records and focus; preserves pending word, `STM`, and `Motor` canvas.
- **Optional sensory field (`sensoryField=true`):** `model.sensory_readout()` exposes observed vs imagined lanes separately before blending. Imagination supplies neither a sensory receipt nor memory admission.

## Attention

- **Reads:** `CognitiveState` (present + delayed primed concept lanes, temporary `BindSymbolLinks` pools, `Proprioception`, optional percept rows) and `STM` live roots in prefix order (`SharedEncoding.pump_fields` / `root_view`). Nothing else.
- **Output:** one score per menu operator (`OperatorCritic`; `noBackprop=true` and `sigmaPiCostCritic=true` are always enabled; the legacy linear `local_cost` / `Bellman` chooser is retired).
- **Motor commitment:** under `singlePump=true`, `act` commits strokes directly from the pre-edit snapshot; only accepted strokes enter the next ascent via `Proprioception`.

## State

### Attention as a four-valued question

Every evidence slot carries two unsigned lanes `(for, against) ∈ [0, 1]²`:

| Lanes `(for, against)` | Value | Meaning |
| --- | --- | --- |
| `(+, 0)` | `T` (true / present) | Affirmed evidence only. |
| `(0, +)` | `F` (false / absent) | Denied evidence only. |
| `(+, +)` | `B` (both) | Contradictory / discontiguous evidence. |
| `(0, 0)` | `U` (unknown / neither) | Unobserved or ignored. |

`.state` marks provenance (observed vs imagined vs recalled) so inference cannot forge observations.

## Operators

### Kinds

| Kind | Target | Operators |
| --- | --- | --- |
| Sensory | `PS` (`SensoryCortex`) | `look`, `blink`, `analyse`, `synthesize` |
| Graph | All orders of `CS` | `cognize`, `imagine`, `intuit`, `wholes`, `parts`, `extend`, `intend`, `lift`, `lower` |
| Level | `Sigma` / `Pi` at one order | `conceptualize`, `visualize`, `symbolize`, `interpret` |
| Idea | Intension in `STM` | `conjunction`, `disjunction`, mereology, identities, `noun`, `verb`, `implies`, arithmetic |
| Field | Live `CS` extension | `apply`, `bind`, `intersection`, `union`, `negate` (`not`), `ignore` (`non`), `nothing`, `everything`, `measure`, `sign` |
| STM | `CognitiveState` | implicit acquisition, `activate(τ)`, `store`, `recall` |
| Side-effect | External / control | `act`, `remember`, `done` |

### Signatures & Contracts

Declared in [`complete.grammar`](../data/complete.grammar) and exposed by `Grammar.operation_signatures()` ([Language.py](../bin/Language.py)):

| Arity `in → out` | Form | Examples |
| --- | --- | --- |
| `0 → 0` | `f()` | `look`, `activate`, `store`, `recall`, `act`, `done` |
| `1 → 1` | `O1 = f(I1)` | `symbolize`, `interpret`, `project`, `sign`, `not`, `non`, `pending`, `lift`, `lower`, `marker`, `measure`, `recall` |
| `2 → 1` | `O1 = f(I1, I2)` | `part`, `whole`, `implies`, `conjunction`, `disjunction`, `add`, `subtract`, `multiply`, `divide`, `modifier`, `surface`, `bind`, `overlap`, `underlap`, `complement`, `connected`, `internalIdentity`, `externalIdentity`, `referentialIdentity`, `synthesize` |
| `1 → 2` | `I1, I2 = f(O1)` | Generate operands of `part`; `analyze` a synthesized percept |
| `2 → 2` | `O1, O2 = f(I1, I2)` | `swap` (self-inverse) |

Head roles: `bind`, `symbolize`, `pending` take `I1`; `surface` takes `I2`; `whole(A, B) ≡ part(B, A)`; `inferBackward` exchanges `infer`'s operands.

### Loop Operators

| Operator | Reads | Requires | Writes |
| --- | --- | --- | --- |
| `look` | Sensory request | — | `STM`, activation |
| `activate(τ)` | Cached pair | Occupied delay | New present at full recency |
| `apply` | Root | Root | `STM`, activation |
| `act` | Attention and focused point | Motor room | Opaque point, location and pressure |
| `store` | Focused idea and closed syntax | Available sentence quota | Staged durable idea |
| `recall` | Focused cue | Best resident match, repeatable | Retrieved point and projected extension |
| `remember`, `forget` | Deferred MTM modifiers | Disabled | None |
| `conceptualize` | Buffer | Percepts in buffer | Activation |
| `visualize` | Newest cached field | — | Sensory expectation |
| `imagine` | Active concepts | — | Imagined record (`sensoryField`) |
| `parts`, `wholes`, `cognize`, `extend`, `intend` | Field | — | Activation |
| `intersection`, `union` | Cached extensions at delays zero and one | — | Bilattice result at delay zero |
| `noun`, `verb` | Field | — | Activation (strongest single noun/verb) |
| `nothing`, `everything` | — | — | Activation (clear / set 1) |
| `done` | — | — | — (closes sentence) |

#### Sentence syntax

The start symbol `REL` is the checkpoint spelling of orderless `R`.
An `IDEA` has type `Sk`. At a single moment `S0` allows `N0` and `E0`.
The first predicate with temporal extent is `V1`, alongside `N1` and `E1`.

```text
S    → IDEA | REL
IDEA → event | pending(IDEA)
     | non(IDEA) | lift(IDEA) | lower(IDEA) | measure(IDEA) | marker(IDEA)
     | add(IDEA, IDEA) | subtract(IDEA, IDEA) | multiply(IDEA, IDEA) | divide(IDEA, IDEA)
     | symbolize(IDEA) | interpret(IDEA) | sign(NODE) | project(NODE)
     | surface(IDEA, IDEA) | bind(IDEA, IDEA) | modifier(IDEA, IDEA)
R    → part(NODE, NODE) | whole(NODE, NODE) | implies(R, R) | define(NODE, NODE)
     | overlap(NODE, NODE) | underlap(NODE, NODE) | complement(NODE, NODE) | connected(NODE, NODE)
     | internalIdentity(NODE, NODE) | externalIdentity(NODE, NODE) | referentialIdentity(NODE, NODE)
     | conjunction(R, R) | disjunction(R, R) | not(R)
     | is(NODE) | is_not(NODE) | measure_rel(NODE) | measure_lp(NODE) | collapse(NODE)
```

Ill-typed reductions are permitted under `learnedLegality=true`: stack unchanged, billed as a failed action. **Invariants:** application consumes arity; recursion consumes time; neither forces an order lift.

### Field Operators & Noun/Verb Arity

- **Temporal arity (`concept_temporal_arity`):** **noun** reads one tick (all edges in current order); **verb** reads the delayed state (order `k` at `t-1` and order `k+1` at `t`).
- **Field ops:** `apply` (1, present idea to field), `bind` (2, link temporary `MTM` symbol unifying identity), `intersection` (2, `(min for, max against)`), `union` (2, `(max for, min against)`), `not` (1, swap lanes), `non` (1, clear both lanes), `nothing` (0), `everything` (0), `measure` (1, cancel shared lane mass), `sign` (1, entailment).

### Mereology, Identity & Implication

- **Code-level** (`part`, `whole`, `proper_part`, `degree`, `parts`, `wholes`, `overlap`, `underlap`, `fusion`, `intersection`, `union`): coordinatewise comparison on `[0, 1]^d` within one order and revision; across orders, decode to the common basis (`CodeMereology.cross_order_codes` / `Salience.reverse_lanes`) first. *(Open ruling: under linear `columnNormalizedSigmaPi=true`, `Salience.above` splits unit mass `1/k` across `k` children; see `todo.md`.)*
- **Graph-level** (`equal`, `boundary`, `complement`, immediate vs transitive links, operand order, spatial adjacency): structural graph operations.

| Operator | Kind | Definition |
| --- | --- | --- |
| `whole(A, B)` | Code | `part(B, A)` |
| `overlap(A, B)` | Code | Common witnesses of `part(X, A)` ∧ `part(X, B)` |
| `underlap(A, B)` | Code | Common witnesses of `part(A, X)` ∧ `part(B, X)` |
| `complement(A, B)` | Graph | Parts of `B` absent from `A` (requires `part(A, B)`) |
| `boundary(A, B)` | Graph | ∃ whole `W ∈ underlap(A, B)` whose immediate constituents are exactly `{A, B}` |
| `connected(A, B)` | Graph / Grounded | `overlap(A, B)` ∨ `boundary(A, B)` ∨ adjacent spatial cells |
| `equal(A, B)` | Graph | Symmetric node tie (does not merge raw placement codes) |
| `internalIdentity(A, B)` | Graph / Profile | Represented parts profiles agree both ways |
| `externalIdentity(A, B)` | Graph / Profile | Represented wholes profiles agree both ways |
| `isomorphicIdentity(A, B)` | Graph / Profile | `conjunction(internalIdentity(A, B), externalIdentity(A, B))` |
| `referentialIdentity(A, B)` | Graph | Same reference, or referents recursively satisfy this rule |

**Three readings of implication:** `implies(A, B)` = temporal following (records order, never fires `B`); `part(A, B)` = inclusion; `part(token, type)` = taxonomic membership (use existing type directly, or `lift(B)` when abstracting).

### Side-effect Operators

| Operator | Contract |
| --- | --- |
| `act` | Write live activation stroke to `MotorCortex`; leaves `STM` untouched. |
| `remember` | Stage closed, unrecorded WFF root for `LTM` with existing `.state`; enters discourse context at close. |
| `done` | Terminate the sentence operator loop. |

### Thoughts

| Operand kinds | Thoughts |
| --- | --- |
| 1 meaning | `act`, `bind`, `not`, `non`, `measure`, `intuit` |
| 1 description | `recall` (best MTM match, with LTM search at the break when partially resident; miss leaves question open; concludes nothing) |
| 1 concept | `exist` |
| 2 event references | `implies` |
| 2 concepts | `part`, `is-a`, `has-a`, `define`, `boundary`, `internalIdentity`, `externalIdentity`, `referentialIdentity` |
| 2 references | `infer` (`inferBackward` swaps operands) |

## Online verb learning and sleep

- **Online verb lesson:** adjacent observed states `(s_{t-1}, s_t)` score `verb(s_{t-1}) → s_t` and `verb⁻¹(s_t) → s_{t-1}`.
- **Sleep (offline):** consolidation, replay, and LTM forgetting run **exclusively** in Sleep (never at sentence, document, epoch, or request boundaries). Replay trains only on observed transitions and adds no trust.

## Further reading

- [Attention](Attention.md) — Shapes, weights, execution schedules, and optimizer ownership.
- [Attention downward-pass spec](plans/2026-12-19-attention-downward-pass.md) — Opt-in `GraphPump.attend` integration.
- [Operator Catalogue](OperatorCatalogue.md) — Every grammar spelling mapped to its test.
- [Params](Params.md) — XML configuration defaults and contracts.
- [STM spec](plans/2026-12-09-stm-cognition-and-bind.md) — Decaying activation, temporary pools, `.state`.
- [Glossary](Glossary.md) — Term definitions.

Item 0.8: `NODE` accepts either syntactic category only at a defined dictionary
row or a preallocated temporary bind identity. STM intensions retain `IDEA`
contracts. Node `.state` holds independent OA/FA evidence; `.phase` retains
the old two-coordinate wordline position. The state readouts preserve the
source and their operator/child links. Boolean ties use an oriented bias;
negating a phrase reverses that bias as well as exchanging its lanes.
