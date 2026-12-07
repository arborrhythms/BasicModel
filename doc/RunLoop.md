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
The model uses its current context to estimate which percepts and symbols it expects to find. It compares expectation with arrival, tracking what was missing and what arrived in excess.
- **Priming**
Activation spreads once through learned conceptual links, including links from the preceding step. A related concept can consequently become more available at one location before the model directs its next look there.
- **Top-down Reconstruction**
The model works back from its current reading toward the percepts that would account for it. Where several readings fit, their reconstructions can point attention toward the part of the input that distinguishes them.

## Multiple Focussed Attention Rounds

On each round the model chooses an operation according to the current field, the request, and what it holds in short-term memory (STM). 
A look can narrow the evidence, a thought can change what is available for the next round, and an action can contribute to the requested output.

### System1 Operations
These operations control what the model attends to, retains, releases, or sends to action. A row can take them in different orders and repeat a look while ambiguity remains.
  - **`attend`** — Select a location or subset of the input and replace the current look’s percept buffer. A later look can examine the final *s* while evidence for both *cat* and *cats* is still available. It incurs a reconstruction gain when it is called and matches the input.
  - **`push`** — Register selected material from the current look in STM. The retained occurrence remains available after another look replaces the percept buffer.
  - **`pop`** — Remove the item at the head of STM from the sequence waiting to be processed. This draft uses the name for removal and describes what is done with the item under `think` and `act`.
  - **`act`** — Route selected material to the output system. For a spoken answer, the system realizes that material as part of the response. It incurs an output gain when it is called and matches the output.
  - **`close`** — End the focussed rounds for this input. The response consists of what the model has emitted and can be empty.
  - **`query`** — Search long-term memory for a held meaning under the available work budget. The result keeps the question that was searched, including when it remains unanswered.
  - **`cognize`** — Do a round of bottom-up and top-down processing with the current state (vertical, synchronic). One call runs both Π and Σ across the available orders in the current look.
  - **`select`** — Select the current learned associations (within the pi-sigma that updates the cognitive field).
  - **`process`** — Apply learned associations to the current conceptual state, which evaluates its selected operation on that state.
#### Relations on individual Sigmas and Pis
  - **`conceptualize`** — Call Σ to form a whole from the selected parts and give it a concept code at the next order. Its pass-through symbol lets another Σ take that whole as one part, as when a wheel made from a hub, spokes, and rim becomes part of a bicycle.
  - **`visualize`** — The inverse of conceptualize.
  - **`symbolize`** — Call Π to read properties of the attended whole from concept codes in its order, weighting their contributions by the evidence in this look. Each property is available by its symbol, and a pass-through concept can carry it to the next order so that another Π can read a broader property.
  - **`interpret`** — The inverse of symbolize.

### System2 Operations
These operations work on the meaning and grammatical structure of the material the model is considering. The grammar distinguishes building an expression, evaluating a completed expression in thought, and unfolding a meaning for output.
  - **`think`** — Bring the top STM entry into cognition and isolate it, as apoha does.
 (horizontal, diachronic).
  - **`infer`** — Use a premise and an applicable rule (such as a verb, inference) to derive a consequence. This is an alias for process; it carries the current network state to tis mereological whole, consequent, or implication.
  - **`parts`** — Illuminate the parts, anteceedents, or things that imply a cognitive state.
  - **`wholes`** — Illuminate the wholes, consequents, or the things that are implied by a cognitive state.
  - **`implies`** — Build a conditional relation from an antecedent and a consequent. Its conceptual evaluation asks how far the antecedent is contained in the consequent.
  - **`interpret(symbolize(X))`** — The two operations of the relations above, taken on a concept the tree holds: `symbolize` finds the symbol that holds X, and `interpret` finds the other concept that symbol holds. From a word this is its object, which lets a retained word serve as an operand by virtue of its meaning; from an object it is its word, which supplies a word that can be emitted for the object the model has in mind. This replaces the separate `interpret` and `name` of earlier drafts (2026-12-06).
  - **`next`** — push(drop()), which takes the head of the tree and makes it the tail, and uses the rightmost branch of that new tail to be the new head. This is a no-op fo a tree with only
  - **`bind`** — Connect an open reference in a meaning to an accessible candidate in MTM. The result records the selected referent and the evidence for that choice.
  - **`ask`** — Turn a meaning into a question, carrying forward any roles still open. A completed question can request a subgoal or a memory search for an answer.
  - **`define`** — Declare an identity evidence between the two terms of a proposed definition: "is".

### Binary operations on concepts
  - **`union`** — Form a reading that admits either operand. On paired evidence it takes the greater support for and the lesser support against.
  - **`intersection`** — Form a reading that satisfies both operands. On paired evidence it takes the lesser support for and the greater support against.
  - **`is-a`** — this is a definition between two operands across the PI relation.
  - **`has-a`** — this is a definition between two operands across the SIGMA relation.
  - **`add`** — Add the operands coordinate by coordinate in the model’s arithmetic representation. The result is mapped back into the bounded concept coordinates.
  - **`subtract`** — Subtract the second operand from the first in that representation. A negative difference is clipped to zero before mapping back.
  - **`multiply`** — Multiply the corresponding coordinates of the two operands. The resulting products are mapped back into the bounded concept coordinates.
  - **`divide`** — Divide the first operand’s coordinates by the corresponding coordinates of the second. The implementation handles zero denominators explicitly and bounds the returned values.
  - **`swap`** — Exchange the two children of a binary node. This gives the model the opposite argument order while retaining both children.

### Unary operations on concepts
  - **`negate`** — Negate a reading by exchanging its evidence for and against. A reading with evidence on both sides still has evidence on both sides after negation.
  - **`measure`** — Decide a truth value by combining (or collapsing) its evidence for and against. This eliminates contradiction (both).
  - **`ignore`** — Withhold affirmation and denial of the operand. The marked operand remains available as a witness even though its two evidence values are cleared.
  - **`lift`** — Raise an operand by one conceptual order. The raised value can fill a grammatical role at that higher order.
  - **`lower`** — Take an operand down one conceptual order. The complete grammar calls this unary operation `lower` and selects the implementation named `lower_unary`.

### Misc. Syntactic operations
  - **`compound`** — A compound corresponds to the fragment of a sentence that occurs at some derivation of the grammar (i.e. it may comprise multiple words).
  - **`surface`** — Attach a surface trasformation to a word (tense, aspect) with the rest of the sentence as context.
  - **`marker`** — Apply a learned grammatical marking to one operand. The choice among the marker’s learned effects depends on the operand (it may be punctuation or verbal syntactic sugar).

### Future Work
  - **`synthesize(parts)`** — Unite perceptual parts into a whole.
  - **`analyze(whole)`** — Divide perceptual wholes into parts.
  - **`overlap`** — 
  - **`underlap`** — 
  - **`complement`** — 
  - **`connected`** — 
  - **`internaIdentity`** — 
  - **`externalIdentity`** — 
  - **`isomorphicIdentity`** — 
  - **`referentialIdentity`** — 

### Obsolete
  - **`isTrue`** — Retrieve the evidence for and against a stated meaning. If the question refers to a particular stored episode, use that episode’s evidence.
  - **`isPart`** — Check recorded relations and the learned taxonomy for evidence that one referent is part of another. When one role is open, the model can retrieve a candidate and the link that supports it.
  - **`isWhole`** — Check whether one referent is a whole containing the other. This uses the same evidence search as `isPart` with the roles exchanged.
  - **`isEqual`** — Retrieve stored evidence that two referents are equal. The result can carry evidence for and against the asserted identity.
  - **`verb`** — alias for infer()
  - **`change`** — alias for verb()
  - **`modifier`** — Was adverb, disappears when we realize that ADV = VP, so ADV(VP)(NP). also note ADJ = N . 
  - **`preposition`** — Form a phrase around the preposition’s object. The operation carries the object’s meaning and modifies its spatial relation.
