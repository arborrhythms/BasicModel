# MTM Identity Superposition, Summit Co-Activation, Online Type-Raising & LTM Triangulation

Status: **Design spec (2026-12-21) — scheduled under Item 0.9.**

## 1. STM, MTM, and LTM Roles

- **STM (per-lane, 8 roots, outside the graph):** Holds the active parse tree for one batch lane. Seated nodes store pointers/row references into the symbol graph for bottom-up/top-down activation transfer; unseated dynamic compositions hold inline intension vectors and interact with the graph via `project()` ([2026-12-21-intension-extension-duality-and-imagination.md](2026-12-21-intension-extension-duality-and-imagination.md)).
- **MTM (bounded working cache on LTM, holding $S_0$ and $S_1$):** Holds both concrete entity mentions ($S_0$) and stitched event/identity entries ($S_1$). An identity is represented as $S_1$ entries stitching together $S_0$ participants, referencing graph symbols and/or LTM rows.
- **LTM (durable graph and episodic store):** Backed store promoted via `remember()` and `Sleep`.

## 2. Soft-Superposition `bind()` & Markov Temporal Salience

`bind()` introduces the current node as a probabilistic candidate across existing MTM identity chains — there is no hand-coded coreference resolver. Selection combines a **finite-order Markov temporal salience prior** (exponentially decaying recency since each chain's last mention) with **$\Pi$ content/type compatibility**:

$$
s(c_k \mid m_t) \propto P_{\text{Markov}}(c_k \text{ at } t \mid \Delta t) \cdot \Pi\!\bigl(\text{features}(m_t),\, \text{features}(c_k)\bigr).
$$

Competition is normalized across active MTM chains $c_1, \dots, c_M$ **plus the unexplained reference/bias neuron** ([FormalSpec](../FormalSpec.md#6-normalization-and-regularization)), which absorbs mass when no existing chain matches (signaling a novel individual). Ambiguous mentions stay in soft superposition until subsequent clauses sharpen the distribution through $\Pi$ compatibility.

## 3. Summit Co-Activation

MTM runs at **summit** (after Ascend, before Descend):

1. Active references in `CognitiveState` weight each MTM $S_1$ chain by its current superposition mass.
2. Each weighted $S_1$ chain co-activates its stitched $S_0$ participants inside `CognitiveState`.
3. Retaining active stitches in MTM across multiple rounds drives ordinary $\Sigma/\Pi$ concept learning in the graph purely through co-activation (with attachment/aversion forming once an identity consolidates into a single concept).

## 4. Immediate Online Type-Raising in MTM

When distinct $S_0$ tokens bind to the same handle — for example, `"Alec is he"` followed later by `"Greg is he"` — MTM **immediately type-raises** the handle (`he`) to an order-$(k+1)$ disjunctive type over `{Alec, Greg}` rather than equating `Alec = Greg`. The Markov recency prior keeps the newest referent (`Greg`) dominant as the active binding and lets older pronoun ties decay before `Sleep` / LTM consolidation.

## 5. Multi-Call `query()` & Triangulation via LTM Use Count

- `query()` immediately pulls content matches from **MTM** and dispatches an **LTM lookup** delivered at the **next brick boundary**.
- Content-based LTM retrieval incorporates each row's **LTM use count** (incremented on hits), enabling several vague `query()` calls across successive bricks to naturally **triangulate** onto one individual.
- Training across distinct episodes forces the graph and chooser to rely on `query()` / `remember()` over MTM and LTM rather than memorizing ephemeral identities in static weights alone.

## 6. Acceptance Checks

1. `query()` returns immediate MTM cache hits and delivers the corresponding LTM lookup at the next brick boundary (zero synchronous cross-brick leak).
2. Repeated vague `query()` calls across successive bricks triangulate onto the shared target individual via LTM use-count reinforcement.
3. Binding `"Alec is he"` then `"Greg is he"` immediately raises `he` in MTM to an order-$(k+1)$ type over both tokens without equating `Alec` and `Greg`, while recency favors `Greg`.
4. Summit co-activation of retained MTM $S_1$ stitches transfers activation across their $S_0$ participants and increases learned $\Sigma/\Pi$ association weights without a separate resolver.
5. `bind()` → `ChunkJournal` handoff repaired (nonzero identity transactions and preserved lexical leaf addresses, closing the gap recorded in [Testing](../Testing.md#where-binding-stops)).
