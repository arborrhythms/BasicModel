# Proposed STM interface to cognition

STM is a graph operator with a symbolic workspace. Cognition processes percepts, compiles treelets, and drives motor output. STM exchanges symbols with cognition. Only `bind()` gives STM explicit access to MTM.

`.state` is left out of `attend()` and `bind()`, continuing to reference individual understandings of the same reality (such as alternative sentence parses held in MTM), while competing event and binding interpretations can continue to run across explore/exploit rounds (`architecture.singlePassExplore=false`).

| Operation | Effect |
|---|---|
| `attend()` | Pump cognition one step. Advance `.when` and the temporal delays together. Observations carry their source `.where` and observation tick `.when` without modifying `.state`. |
| `enqueue()` | Pull the symbol for the highest eligible conceptual activation into STM, carrying the source occurrence’s `.where` and `.when` even if enqueued later. |
| `dequeue()` | Compile the head treelet directly in cognition (using a preallocated per-stream high-order `Pi` slot when novel or unpromoted) and present its result symbol to cognition. An enclosing application keeps a reference to that result. The next `attend()` propagates the write. |
| `drop()` | Release the head treelet without compiling or presenting its result. Shared children remain available. |
| `bind(o1, o2)` | Attention guides MTM to select antecedent occurrence `o1` using the graph context of mention `o2`. Activate a temporary equivalence class in a preallocated pool of high-order `Sigma`s by replacing zero membership with the bound occurrences as members (or adding `o2` to `o1`’s existing pool `Sigma` for flat transitivity). |
| `query()`, `act()` | Request information or an action through cognition. |

## Temporary `Sigma` and `Pi` pools

Both `bind()` (high-order `Sigma` equivalence classes over occurrences) and `dequeue()` (high-order `Pi` compositions compiled in cognition) operate over preallocated fixed-size pools initialized to zero membership, avoiding dynamic node allocation inside the compiled loop.

Because temporary bindings and compiled treelets differ across batch streams `b ∈ [0, B)` and explore/exploit trials, pool membership tensors live as per-stream runtime state (reset or restored between explore/exploit rounds and sentences), rather than as in-place mutations on shared batch-global `nn.Parameter` weights.

## Identity, `.state`, and event space

MTM retains occurrence histories (with immutable source `.where`, `.when`, and occurrence references) and manages the temporary `Sigma` pool for attention-guided `bind()`. Pool `Sigma` members are occurrences rather than bare type concepts, so unifying a coreference chain (`box → it₁ → it₂`) into one flat equivalence class `S_k = {box, it₁, it₂}` never conflates distinct objects observed in the same look.

Time-ordered retrieval over an equivalence class’s members (taking the latest state at or before query `.when`) recovers updated conditions (filled at the move) while preserving earlier conditions (`empty` at `t₀`). Cognition supplies the relationships among histories in event space; a literal wave equation would require a separate specification of amplitudes and their evolution.

`.state` addresses individual understandings of the same reality (alternative parses held in MTM), and alternative interpretations of an event or ambiguous binding can continue to run across explore/exploit rounds (`singlePassExplore=false`) without mutating shared observations in place.

Occurrences from the same look keep distinct occurrence references. Binding lets attention form a temporary equivalence class over occurrences while preserving observed particulars. Generalization can disregard a different distinction: two objects with separate histories can satisfy the same intension for a particular action.

## Acceptance checks

- From identical starting states, run `enqueue → drop → attend` and `enqueue → dequeue → attend`. Both advance one tick. Only the second compiles the head treelet in cognition and presents a result symbol (propagated on the next `attend`).
- Attend to two occurrences, then enqueue them in reverse order. Each retains its own source observation tick `.when` and place `.where`.
- Read “The box was empty. I put bricks in it. Then I moved it.” After `bind(box, it₁)` and `bind(it₁, it₂)`, all three occurrences share one flat high-order `Sigma` equivalence class while retaining their respective observation ticks. Time-ordered retrieval recovers both the box and its filled condition at the move, while retaining its earlier empty condition.
- Give “it bit me” two plausible antecedents. Keep the cat and dog source place and tick unchanged. Across explore/exploit rounds (or distinct `.state` understandings), one reading binds the mention into the cat’s temporary `Sigma` equivalence class and the other into the dog’s with no cross-round leakage.
- Observe two boxes in one look. Either can hold the bricks. Move just one and ask which moved. Both qualify for containment, while moving one binds only the moved occurrence into the motion event so only the moved occurrence answers which moved.

## Philosophical reading

In Stcherbatsky’s account of Buddhist logic, perception presents particulars and conceptual judgment can treat distinct particulars alike for a purpose. Here attention can disregard their differences in a containment judgment and recover them in a judgment about motion. This is an architectural interpretation of abstraction and exclusion (*apoha*). [Stcherbatsky, *Buddhist Logic*, vol. I](https://mahajana.net/en/texts/buddhist-logic.pdf) · [Dharmakīrti](https://plato.stanford.edu/entries/dharmakiirti/)

The project's reading of Yogācāra gives MTM the continuity that *manas* grasps and associates LTM with the eighth, store consciousness (*ālaya-vijñāna*). Here `bind()` makes that distinction operational: a succession of occurrences is available in MTM, and attention forms temporary `Sigma` equivalence classes over them as one continuing thing while `.state` indexes distinct understandings of the same reality. Tracking the box is ordinary conventional identification. Taking one such continuity as an inherently enduring “I” is the closer analogy to the afflicted seventh consciousness. Multiple state-indexed histories are the model's extension of that account. [Project philosophy](../Philosophy.md) · [Stanford Encyclopedia of Philosophy, Yogācāra §2.1](https://plato.stanford.edu/entries/yogacara/#DefiMind)
