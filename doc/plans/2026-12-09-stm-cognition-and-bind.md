# Proposed STM interface to cognition

STM is a graph operator with a symbolic workspace. Cognition processes percepts and drives motor output. STM exchanges symbols with cognition. Only `bind()` gives STM explicit access to MTM.

| Operation | Effect |
|---|---|
| `attend()` | Pump cognition one step. Advance `.when` and the temporal delays together. Increment the look’s `.state` index. Observations carry the state of the look that produced them and retain their source `.where`. |
| `enqueue()` | Pull the symbol for the highest eligible conceptual activation into STM, carrying the source occurrence’s look state even if enqueued later. |
| `dequeue()` | Compile the head treelet and present its result symbol to cognition. An enclosing application keeps a reference to that result. The next `attend()` propagates the write. |
| `drop()` | Release the head treelet without presenting its result. Shared children remain available to other readings. |
| `bind(o1, o2)` | Attention selects antecedent `o1` from MTM using the graph context of mention `o2`. Assign `o2.state = o1.state` in this reading. |
| `query()`, `act()` | Request information or an action through cognition. |

## Identity and event space

MTM retains identity histories and the bindings available to attention. Each attended look supplies a fresh initial timeline index. Binding copies the antecedent’s current timeline onto the target occurrence. A later mention can thus inherit an earlier binding through an intervening mention. The target’s original observation tick and place remain available even after its state changes.

A reading consists of the bindings made together. Alternative readings can share an observation and retain different bindings for it. The state index addresses a timeline. Cognition supplies the relationships among histories in event space. A literal wave equation would require a separate specification of amplitudes and their evolution.

Occurrences from the same look share an initial state and keep distinct occurrence references. Binding lets attention disregard a difference in timeline for a given reading while preserving the observed particulars. Generalization can disregard a different distinction: two objects with separate histories can satisfy the same intension for a particular action.

## Acceptance checks

- From identical starting states, run `enqueue → drop → attend` and `enqueue → dequeue → attend`. Both advance one tick. Only the second presents a result symbol.
- Attend to two occurrences, then enqueue them in reverse order. Each starts with the state of its own look.
- Read “The box was empty. I put bricks in it. Then I moved it.” After `bind(box, it₁)` and `bind(it₁, it₂)`, all three occurrences carry the box’s timeline and retain their respective observation ticks. Recover both the box and its filled condition at the move, while retaining its earlier empty condition.
- Give “it bit me” two plausible antecedents. Keep the cat and dog bindings at the same source place and tick. In one reading the mention inherits the cat’s current state and in the other it inherits the dog’s.

- Observe two boxes in one look. Either can hold the bricks. Move just one and ask which moved. Both qualify for containment while only the moved occurrence participates in the move.

## Philosophical reading

In Stcherbatsky’s account of Buddhist logic, perception presents particulars and conceptual judgment can treat distinct particulars alike for a purpose. Here attention can disregard their differences in a containment judgment and recover them in a judgment about motion. This is an architectural interpretation of abstraction and exclusion (*apoha*). [Stcherbatsky, *Buddhist Logic*, vol. I](https://mahajana.net/en/texts/buddhist-logic.pdf) · [Dharmakīrti](https://plato.stanford.edu/entries/dharmakiirti/)

The project's reading of Yogācāra gives MTM the continuity that *manas* grasps and associates LTM with the eighth, store consciousness (*ālaya-vijñāna*). Here `bind()` makes that distinction operational: a succession of occurrences is available, and attention can take them as one continuing thing. Tracking the box is ordinary conventional identification. Taking one such continuity as an inherently enduring “I” is the closer analogy to the afflicted seventh consciousness. Multiple state-indexed histories are the model's extension of that account. [Project philosophy](../Philosophy.md) · [Stanford Encyclopedia of Philosophy, Yogācāra §2.1](https://plato.stanford.edu/entries/yogacara/#DefiMind)
