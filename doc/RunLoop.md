# The Model Loop

The model runs in a loop after an input is presented. The model first attends to the input with open attention, then chooses to attend, remember, think, and act until it closes the round.

## One Open Attention Round
The model takes one broad reading of the available input before choosing a focus. The result is a cognitive state, a field of percepts, concepts, and symbols, with evidence for and against each one.

- **Bottom-up Cognition**
The model represents the input to the concepts and symbols they support. It carries location forward so that similar content at two places can still be examined separately.
  - **Perceptual Space**
The model registers what occurred and where and when it occurred. In text, the ending of *cats* supplies an observable difference from *cat*, even though the words share most of their parts.
  - **Conceptual Space**
Percepts activate candidate concepts with independent amounts of evidence for and against each one. At the *cats* occurrence, both *cat* and *cats* can have positive evidence, and either can also have negative evidence.
  - **Symbolic Space**
Learned signs and their ties to concepts make possible symbolic readings available. A word occurrence can therefore participate in grammar while retaining the location and form by which it was recognized.
- **Expectation**
For attention, `reverse()` projects the current concept activations back onto the percepts available to the look (up to `attendedPercepts`, currently 256 by default). The expected percept activity at the requested place and time can be compared with what arrives there.
- **Priming**
Activation spreads once through learned conceptual links, including links from the preceding step. A related concept can consequently become more available at one location before the model directs its next look there.
- **Top-down Reconstruction**
The model works back from its current reading toward the percepts that would account for it. Where several readings fit, their reconstructions can point attention toward the part of the input that distinguishes them.

## Multiple Focussed Attention Rounds

On each round the model chooses an operation according to the current field, the request, and what it holds in short-term memory (STM). 
A look can narrow the evidence, a thought can change what is available for the next round, and an action can contribute to the requested output.
#### Expected STM traversal for comprehension

Visit the operator tree in preorder (root, left subtree, right subtree). For a predictor application, `think()` presents the current STM reference via internal `apply()`. Call `cognize()` while the cue is present, then release it from focus. Releasing the cue preserves the recurrent state just computed and the STM links needed to resume a pending operator. Run the final word’s cognitive round before reading the result.

For *brighten(lamp)*, start with every predictor node eligible. The *brighten* round sets the illumination carried into the *lamp* round. Only lit predictor nodes participate in transforming the selected lamp at T0 into its expected state at T1. With no nodes lit, the verb contributes no change. With every node forced lit for both verbs, the illumination carries no distinction between *brighten* and *dim*.

A binary field operation such as `union` takes two `apply` calls within the same mental time step. The first holds the operand by reference. The second combines both operands on their for and against lanes. Neither application calls `cognize()`. Their result is available to the enclosing operation. The same timing applies to binary field intersection. Finish an in-place binary reduction before admitting a verb that depends on its result into the active STM tree. The completed M0 or its reference becomes the operand. The verb can then keep its pending M1 and its selected process units across the noun’s cognitive round. Independent branches retain their grammatical scope.

Each completed `cognize()` advances mental time once. It pumps CS and SS using the input already delivered by `attend()`. PS handles input and subsequent requests for another look. The bottom-up pass reads the held activity across orders. Its top-down pass projects the resulting state back to the basic level, where the prediction is available for the next thought. The two passes share one round boundary. A predicted bright lamp can therefore be present in thought before any percept confirms it. Every graph pump supplies its own unit delay.

### Grammar and runtime names

A CS point or a concept identity can be extended directly. An identity lights its own seat even when another concept has the same code. `extend(..., with_wholes=True)` returns both directions from one starting field. `FieldProjection.extend` reads the point at its order on both evidence lanes. At higher orders it calls `cs_reverse_presence` to descend to the basic level. At order zero the matched field is already at that boundary. A point can be newly composed and have no stored symbol identity.

The complete grammar declares operations by phase. The STM chooser also supplies tree controls. The following inventory uses the dispatch spellings in [complete.grammar](../data/complete.grammar) and [Language.py](../bin/Language.py).

| Phase | Operations |
| --- | --- |
| Percept synthesis and analysis | `stop`, `boundary`, `uniform`, `synthesize` |
| Compose and generate | `intersection`, `union`, `symbolize`, `interpret`, `part`, `whole`, `implies`, `ask`, `not`, `non`, `lift`, `lower`, `add`, `subtract`, `multiply`, `divide`, `compound`, `surface`, `swap`, `marker` |
| Additional compose rules | `sign`, `bind`, `measure`, `pending` |
| Thought at a completed boundary | `ask`, `query`, `part`, `whole`, `not`, `non`, `bind`, `exist`, `define`, `infer`, `inferBackward`, `intuit`, `implies`, `act`, `measure` |
| Loop controls | `attend`, `retain`, `enqueue`, `dequeue`, `next`, `drop`, `act`, `done`, and the grammar's sixteen delimiter choices (`Delimiter1` through `Delimiter16`) |

The specification calls the evidence exchange `negate` (grammar `not`) and the clearing of both lanes `ignore` (grammar `non`). A generated `non` needs its witness to recover the discarded evidence. The traversal names `think` and `cognize` describe the proposed timing of presentation and pumping. The chooser reads STM in prefix order. The tested predictor path recognizes an explicitly declared `change` node, carries its VP selection across the round, and reads its subject on the next forecast. The complete grammar uses the unary `pending` rule to mark an operator subtree. The predictor retains its illumination across the next round. When an operand follows it on the STM vine, the predictor reads that operand through the retained units. A compound can retain the pending subtree and operand as its two children. For a bound order-zero symbol, the selected units specify a shared two-lane update at the operand’s active seats. A point without an addressed seat uses the gated geometric forecast.

The [utterance test](../test/test_item13_pending_utterance.py) teaches the grammar choices and lamp outcomes on three written commands. It reads the fourth, *dim lantern*, with the learned chooser and checks both lights. The lesson supplies word boundaries and attention in text order.

### System1 Operations
These operations control what the model attends to, retains, releases, or sends to action. A row can take them in different orders and repeat a look while ambiguity remains.
  - **`attend`** — Look up percepts by subjective `.where` and `.when`, replacing the current look’s percept buffer. A later look can examine the final *s* while evidence for both *cat* and *cats* is still available. It incurs a reconstruction gain when it is called and matches the input.
  - **`retain`** — Register selected material from the current look in STM. The retained occurrence remains available after another look replaces the percept buffer.
  - **`drop`** — Discard the oldest queued motor pattern. The action buffer and STM tree keep their current contents.
  - **`enqueue`** — Append a snapshot of the prepared motor pattern to this stream’s bounded FIFO. Patterns carry basic-percept identities, activities and location.
  - **`dequeue`** — Move the oldest queued pattern into the output buffer.
  - **`act`** — Emit the prepared output buffer. A cognitive field can prepare it directly through top-down reconstruction, or a dequeue can restore a previously prepared pattern. For a spoken answer, the system realizes that material as part of the response. It incurs an output gain when it is called and matches the output.
  - **`done`** — End the focussed rounds for this input. The response consists of what the model has emitted and can be empty.
  - **`query`** — Use the held cue’s `.where` and `.when` to search across subjective space. Every retained episode is eligible regardless of age. The work budget limits the records read back. The result keeps the question that was searched, including when it remains unanswered.
  - **`cognize`** — Do a round of bottom-up and top-down processing with the current state (vertical, synchronic). One call runs both Π and Σ across the available orders in the current look.
#### Relations on individual Sigmas and Pis
  - **`conceptualize` and `visualize`** — Follow Σ forward from perceptual parts to a conceptual whole, or in reverse from the whole to its perceptual parts.
  - **`symbolize` and `interpret`** — Follow Π forward from a concept to its symbol, or in reverse from a symbol to the concepts it holds.

### System2 Operations
These operations work on the meaning and grammatical structure of the material the model is considering. The grammar distinguishes building an expression, evaluating a completed expression in thought, and unfolding a meaning for output.
  - **`think`** — The cognitive presentation of an STM reference through `apply()`. The name distinguishes this act of thinking from motor `act()`.
  - **`inferBackward`** — Follow an implication from its consequent toward a candidate premise.
  - **`exist`** — Read the available evidence for the completed description from memory.
  - **`sign`** — Keep the lexical carrier at its site so generation can recover its perceptual form.
  - **`infer`** — Use a premise and an applicable rule (such as a verb, inference) to derive a consequence. The next graph pump carries the selected premise to its consequent.
  - **`parts` and `wholes`** — The lower and upper projections of an extension. Starting from the same illuminated concept node or composed point, read downward through the reverse hierarchy for parts and upward through the forward hierarchy for wholes.
  - **`implies`** — Build a conditional relation from an antecedent and a consequent. Its conceptual evaluation asks how far the antecedent is contained in the consequent.
  - **`interpret(symbolize(X))`** — The two operations of the relations above, taken on a concept the tree holds: `symbolize` finds the symbol that holds X, and `interpret` finds the other concept that symbol holds. From a word this is its object, which lets a retained word serve as an operand by virtue of its meaning; from an object it is its word, which supplies a word that can be emitted for the object the model has in mind. This replaces the separate `interpret` and `name` of earlier drafts (2026-12-06).
  - **`next`** — Rotate the head entry and its subtree to the tail. The next entry becomes the head. Rotation preserves an empty or single-entry vine.
  - **`bind`** — Connect an open reference in a meaning to an accessible candidate in MTM. The result records the selected referent and the evidence for that choice.
  - **`ask`** — Turn a meaning into a question, carrying forward any roles still open. A completed question can request a subgoal or a memory search for an answer.
  - **`define`** — Declare an identity evidence between the two terms of a proposed definition: "is".

### Binary operations on concepts
  - **`union`** — Form a reading that admits either operand. On paired evidence it takes the greater support for and the lesser support against.
  - **`intersection`** — Form a reading that satisfies both operands. On paired evidence it takes the lesser support for and the greater support against.
  - **`is-a`** — A definition recorded as an M1 across Π, with a concept on the left and a symbol on the right.
  - **`has-a`** — Membership recorded as an M1 across Σ, with a symbol on the left and a concept on the right.
  - **`part(a,b)`** — Keep the portion of `a` under `b`. Full parthood means the restriction retains all of `a`.
  - **`whole(b,a)`** — Keep the whole of `b` that covers `a`.

  These are the intended binary field results. The existing chart rules construct a relation and carry a parent operand. Implementing the restrictions on two live fields remains open.

  - **`add`** — Add the operands coordinate by coordinate in the model’s arithmetic representation. The result is mapped back into the bounded concept coordinates.
  - **`subtract`** — Subtract the second operand from the first in that representation. A negative difference is clipped to zero before mapping back.
  - **`multiply`** — Multiply the corresponding coordinates of the two operands. The resulting products are mapped back into the bounded concept coordinates.
  - **`divide`** — Divide the first operand’s coordinates by the corresponding coordinates of the second. The implementation handles zero denominators explicitly and bounds the returned values.
  - **`swap`** — Exchange the two children of a binary node. This gives the model the opposite argument order while retaining both children.

### Unary operations on concepts
  - **`negate`** — Negate a reading by exchanging its evidence for and against. A reading with evidence on both sides still has evidence on both sides after negation.
  - **`measure`** — Collapse the operand’s evidence pair in compose or at a thought boundary. For support `p` and opposition `n`, the signed result is `(p − n) / (1 − p·n)`. Equal poles, including two saturated poles, give zero. Positive results occupy the for lane and negative results occupy the against lane by magnitude. For example, `(.8, .5)` becomes `(.5, 0)`. Measurement discards shared evidence, so the grammar provides no generate inverse.
  - **`ignore`** — Withhold affirmation and denial of the operand. The marked operand remains available as a witness even though its two evidence values are cleared.
  - **`lift`** — Raise an operand by one conceptual order. The raised value can fill a grammatical role at that higher order.
  - **`lower`** — Take an operand down one conceptual order. The complete grammar calls this unary operation `lower` and selects the implementation named `lower_unary`.

### Misc. Syntactic operations
  - **`compound`** — A compound corresponds to the fragment of a sentence that occurs at some derivation of the grammar (i.e. it may comprise multiple words).
  - **`surface`** — Attach a surface trasformation to a word (tense, aspect) with the rest of the sentence as context.
  - **`marker`** — Apply a learned grammatical marking to one operand. The choice among the marker’s learned effects depends on the operand (it may be punctuation or verbal syntactic sugar).

### Future Work
  - **Cognitive feedback to PS.** The present PS grammar provides synthesis and analysis faces. The proposed feedback lets cognition request a finer look at the properties of this occurrence (`analyze`) or chunk its parts into a larger percept (`synthesize`). Conflict on both lanes and repeated absence on both lanes are candidate inputs to the learned request. Evaluate on held-out readings at matched accuracy, counting PS work, extra looks and elapsed time.
  - **`overlap`** — 
  - **`underlap`** — 
  - **`complement`** — 
  - **`connected`** — 
  - **`internaIdentity`** — 
  - **`externalIdentity`** — 
  - **`isomorphicIdentity`** — 
  - **`referentialIdentity`** — 

### Retired from the complete grammar

The declarations for `verb`, `change`, `modifier`, `preposition`, `isTrue`, `isPart`, `isWhole` and `isEqual` are commented in their original phases. Grammars that explicitly declare these operators can still use their implementations.
