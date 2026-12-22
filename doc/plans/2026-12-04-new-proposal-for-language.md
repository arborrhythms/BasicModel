# New Proposal for Language

**December 4, 2026 · Integrated item 1.3 design**

Start with one intransitive clause, `S = NP VP`. The noun phrase identifies a
participant through what its events have in common. The verb phrase operates on
that participant's conceptual state. Knowing the clause lets the model recognize
an observed event and anticipate what it would perceive next.

## A field of stuff and a field of process

Let `S` be the field of stuff, learned from what is present in events, and
`P` the field of process, learned from how participants change across events.
A noun selects activations on a subset of the stuff nodes. A verb selects a
subset of the process nodes. The two hypercones and their product describe
the available combinations. A role binding picks out the participant. The process cue selects how the predictor acts on that participant.

For *the lamp brightened*, recognizing the event requires evidence that the
brightening occurred **in the selected lamp**. A steady lamp beside a screen
that brightens gives evidence for both cones separately. It supports a
different pairing in their product. In prediction, holding the lamp fixed and
varying the process gives different possible next states of the same lamp.
Holding brightening fixed and varying the participant lets one learned process
apply to a lamp, a candle, or a screen.

## Learn the NP across events

A particular encounter is an order-zero event. Across encounters, a symbol at
order one or above encodes the pattern of conceptual activations that gives
rise to its activation. A lamp can recur at several places and intensities.
The NP *the lamp* uses the learned pattern to identify a particular lamp in
the present event. Recognizing the lamp again and reconstructing its observed
features give the learner evidence about what belongs to the NP.

One option is for the symbol to retain graded evidence for and against each
constituent's fit. The learned pattern would summarize many encounters, while
the two activations for a particular use would belong to that occurrence.
This is a design choice. A useful comparison is whether the summary preserves
the difference between a feature observed with conflicting evidence and one
the learner has never observed. Both can have the same net activation.

## Learn the VP across changes

Write the sentence idea to LTM. For a VP training example, recover an earlier
state and a later observed state of the **same participant**,
together with the verb concept cued by the sentence. The change in its
conceptual activations supplies the training signal. Read the verb cue and
the initial state before revealing the later observation to the learner.
Existing M0 occurrences and M1 relations can supply references for replay.
Replay needs the two observed occurrences and their shared participant binding. The later target must come from an observation independent of the prediction. The current verb learner already compares states of an identity in
MTM. [State of affairs](../Architecture.md#memory-as-the-development-stage-of-conceptual-space)

Use orthogonal Householder factors for the temporal verb map. For column
activations, write `W = Q_out D Q_inᵀ`. Its reverse is `Q_in D⁺ Q_outᵀ`,
evaluated by applying the same reflections in the appropriate order and
reciprocating each nonzero gain. A zero gain stays zero. This is the
Moore–Penrose inverse of the linear map and is its ordinary inverse when all
gains are nonzero. Neither direction requires a linear solve.

If a verb acts on a masked set of coordinates, both passes must use the same
active subspace. One solve-free construction restricts each reflection vector
to that subspace before forming the reflection. Rotating first and masking
afterward can discard information. The current masked verb inverse uses
`torch.linalg.solve_ex`; the proposed temporal map must support reversal
through its factors on the active subspace.

## Compose the clause and apply its process

**Apply the process to a noun vector.** Let `x` be the activations of the
selected stuff nodes for this participant, indexed by node. This is already
a vector. It can retain both evidence lanes and the participant binding. A
compact projection of it is a further design choice. The VP selects the active
Π–Σ operations that take `x` to a predicted result `y`. A deterministic map
gives one result for a specified input, which can itself be distributed.
[Verb action](../Language.md#words-narrow-the-domain-of-discourse)

**Form a bound conjunction.** Keep the noun and verb activations distributed
and compose them as *this participant undergoing this process*. The resulting
pattern can serve as the sentence intension. Observed transitions of that
participant supply examples of its extension. For *the lamp brightened*, these
can include several later intensities for the same starting intensity.

The two accounts can meet in one learned relation `R(x, v, y)` over the
participant before, the cued process, and the participant after. Given `x`
and `v`, read the supported later states for prediction. Given an observed
`x` and `y`, assess how well the cued verb describes that change for
recognition. The relation can be implicit in the learned weights. Whether
the network supports both readings from one representation is a hypothesis.

### The VP conditions expectation

Keep the higher conceptual orders. Order zero has recurrent wiring: its Π–Σ output feeds back into the input of its next application at order zero. Write the update as `h₀[n+1] = F₀(h₀[n], c[n])`, where `F₀` is the same learned Π–Σ on each pass, `h₀` is the order-zero activation, and `c` denotes the active conditioning cues. The recurrence index n counts computational passes at a single order. Higher orders can learn abstractions such as the process *brighten* across encounters. When that process is active, its cue and the selected lamp condition the order-zero update. The result can feed the next pass and can also be read up the hierarchy. At T0, the NP identifies the participant and supplies its observed state. The VP supplies the process condition, including any bound object or manner modifier. The ordinary forward prediction under that condition gives the expected symbol activations for that participant at T1, on both evidence lanes. For *the lamp brightened*, the very field that answers “what does brightening do to this lamp?” answers “what would I expect to see next in this lamp if it brightened?” The tree supplies scope and can retain the clause idea. Seeing or imagining the clause supplies a cue; an independent observation supplies the outcome.

The existing architecture already has a shared symbol-activation predictor during reading and a vertical spread that reconstructs expected features from the current field. Item 1.3 adds a temporal training case: bind the same participant across observations, make its T1 prediction with T1 withheld, and compare it with that participant’s subsequently observed symbols. Ordered observations replayed from LTM can train the same comparison. Keep the forecast in expectation so attention may seek its confirmation and preserve the discrepancy if the lamp stays dim. Reconstruction of omitted T0 features still has its own target. Holding the target fixed while switching which of two lamps is attended tests whether this shared recurrence preserves occurrence identity. The present implementation also has a separately parameterized activation predictor for the word and field reads; the equation above describes the proposed recurrent architecture. [Current expectation paths](../ExpectationRetention.md)

### Why selecting the predictor can work

Let `x[r]` be the current symbol activations of participant `r`, and let `g[k](v)` be the activation of process component `k` under verb cue `v`. One constructive model on a linear chart is

`predicted[r] = Σ_k g[k](v) W[k] x[r]`.

In this expression, each W[k] collects effective routes through the same Π–Σ weights. A Π unit can form the product of one gate and one participant feature. Σ can collect these products for each output feature. With one gate fully active, the effective map is exactly that component’s matrix. With several gates active the effective map is their weighted sum. A narrow verb cone can consequently control changes across many output coordinates through its outgoing weights. Gates describe process activity. They need no interpretation as probabilities. This is a representability argument. An input-switched recurrent model supplies an independently tested instance of the one-gate construction. [Foerster et al., 2017](https://proceedings.mlr.press/v70/foerster17a.html)

For a two-symbol example, use the coordinates *dim* and *bright*. From a dim lamp, an identity matrix predicts persistence. A second matrix routing both starting states to *bright* predicts brightening or saturation. Both maps use only nonnegative routes. Switching the gate changes the prediction for the very same initial lamp. Swapping which lamp supplies the input and receives the output moves the predicted change. This last property depends on attending and writing to the same occurrence. Pool the lamps before applying the map and the binding is already lost.

During learning, a prediction error on feature `j` trains a route from feature `i` in proportion to the product of its gate and `x[r,i]` (for squared error on the linear output). Thus observations of different nouns can train the same process. If every dimming event involves a screen and every brightening event a lamp, noun identity alone can solve the training task. Cross the nouns with the verbs, withhold one pairing and test both cue swaps. Evidence for and against may each be coordinates of the input and output. Preserve their separate routes in Erasmus. The Householder pseudoinverse above applies to a specified linear map. A weighted sum of inverses generally fails to invert a weighted sum of maps.

### Automatic application during a System 1 pump

**Recursive projection between concept activations.** A lamp at T0 and the same lamp at T1 give two observations from which the learner can recognize *brighten*. Once learned, the process can operate on another lamp before its T1 is observed. Cue the process, then apply the shared forward projection to the bound lamp under that condition. The dependency requires the process activation to remain available. In a synchronous pump a delayed symbol bank (`z⁻¹`) could supply it. In a recursive evaluation the current field or the pending STM node can supply it directly. Whether the existing field and STM suffice without dedicated delayed nodes is a hypothesis.

**Where Ramsification matters.** Consider `chase → black → cat → dog`. While *black cat* is being formed, *chase* remains pending. On return, `C(chase, black_cat)` produces a VP which can itself condition `C(VP, dog)`. The recursive step needs a result that can re-enter the space accepted by the next application. The order-zero feedback path supplies that reusable activation space. Strict upward-only evaluation would exhaust a finite ladder if each nested application consumed a new order. A local rise in order to identify an operator is compatible with returning its result to a reusable order. The symbol that identifies *chase* can still be a cone at one particular order. This proposal changes the path of evaluation and leaves the learned hierarchy available for abstraction. [Orders and temporal recursion](../Orders.md)

**Test grammatical and temporal memory separately.** Hold the number of conceptual orders fixed. Within STM capacity, evaluate successively deeper scoped expressions and check the innermost binding and the resumed outer operation. Compare otherwise identical runs with order-zero feedback enabled and suppressed, keeping the higher-order pathways available in both. Test a second dependent application after a successful first application. For temporal recognition, present two histories ending with the same bright lamp: dim → bright and bright → bright. Recognizing *brighten* requires access to the earlier state or a trace distinguishing the histories. An STM or LTM occurrence, a recurrent state, or a delayed input could supply it. Applying a verb already cued at T0 has no such need for an observed T1.

**What the STM tree contributes.** For *the lamp brightened*, the NP node supplies the selected lamp occurrence and the VP supplies the cued process. At the clause node, those two child roles jointly direct attention in the cognitive field. The expectation graph reads the selected participant and process, produces the expected next symbol activations for that participant, and leaves the distributed extension available in the field. The proposed STM parent retains the composed idea, its child links and the binding needed for a later operation to select that result again. A later clause can change the live field. Re-reading the earlier parent must therefore use its retained content or reconstruct the prediction from its bound children and T0 context. The predicted state is available for thought before a later percept supplies evidence that it occurred. STM already provides a rooted tree with child links, identities, activations and position in space and time. Whether its current node contents suffice for that re-read needs a test. [STM tree](../../bin/Memory.py) · [What a step holds](2026-12-03-item1-4-single-stage-grammar.md#6-what-a-step-holds)

**Can the cognitive graph do the entire transformation?** Yes, provided the highlights carry the operand roles. In *the lamp brightened beside the screen*, highlighting both objects and the verb as an unordered set leaves two candidate patients of the change. The graph needs a way for the selected NP occurrence to control both the input read and the destination of the prediction. A tree-directed evaluation can provide that binding at each dependent node. In System 1, perceptual attention or an already bound participant can supply the same selection without constructing a sentence tree. The proposed division of work puts the learned transformation in one place and permits both routes to use it. The chooser still determines which grammatical operation and scope to pursue during a sentence.

**Implementation boundary and test.** On current main, the sparse-active symbolic phase reads settled activity after the subsymbolic pump. Verb learning can separately apply a language action to a recorded before-state, verb meaning and basis. For a graph implementation, make the scoped process activation readable by the predictor when the noun is supplied. Compare a word cue with a perceptually cued process at a matched T0. Hold T1 back, vary which of two lamps is selected, then suppress the process-to-predictor input while keeping the noun and verb recognizable. The verb-specific prediction should follow the selected lamp and disappear when that input is suppressed. Finally change focus and revisit the first clause through STM. Recovery of its original participant and predicted state checks the tree’s contribution separately. [Symbolic phase](../../bin/Spaces.py) · [Current verb learner](../../bin/VerbLearning.py)

The learned relations in the surrounding scene predict the consequences
for other participants. A lamp brightening inside a
closed opaque box and the same lamp brightening beside a wall can fit the verb
equally well. The visible wall may brighten only in the second scene. Training
on the subsequent percept can teach both the common change and its contextual
reach. Whether shared extension can recover those consequences while preserving
the participant binding is an empirical question.
[Selection from the active field](../extend_proposal.md#superposition-as-selection-from-the-active-field)

### Successive conditioning and arity

Begin with everything lit: the field of conceptual candidates is open to selection. Evidence for and against each candidate remains available. A noun read in this field scopes the activation to the occurrences fitting that noun. Within a larger expression the field may already be conditioned when the noun arrives.

| Form | Order of application | What the Π–Σ network does |
| --- | --- | --- |
| Leaf | NP | Pass the noun through the current field. It supplies a scoped participant activation and consumes no grammatical argument. |
| Unary | Operator, argument | Recognize the operator and cycle it once through the network, raising its representation in conceptual order. Its carried symbolic activation conditions the forward pass of its sole argument. An intransitive VP takes an NP, an ADJ takes an NP and yields an NP, and a manner ADV takes a VP and yields a VP. |
| Binary | Operator, first argument, second argument | Curry the application. The first argument passes through the conditioned network and yields an operator with one argument still open. Carry that result forward as the condition for the second argument. |

For *the dog chased the cat*, use the application order **VP → object NP → subject NP**. The assumption in `VP = VP + NP` is closure under object binding: *chase this cat* is still a VP and can act again. It retains the cat in the target role and now takes one subject. After the dog passes through, the result describes the dog pursuing the cat. To test the intermediate result, reuse *chase this cat* with a second subject without rereading the object. Then swap the participants and check both roles. The existing grammar groups the object with the verb before applying the VP to the subject. [Grammar declarations](../../data/complete.grammar)

In *the dog slowly chased the black cat*, first form the process *slowly chase* by passing *chase* through the condition set by *slowly*. Form the object NP by passing *cat* through the condition set by *black*. Apply the modified VP to that NP, then apply the resulting VP to *the dog*. The STM tree marks each modifier’s scope so its condition applies to its own argument. A black dog beside a white cat must not satisfy *black cat*. This separates binding from the order in which words arrive and supplies a test for a condition leaking into a sibling phrase.

**Preorder traversal for comprehension.** Visit the operator first, then traverse each argument subtree in application order. For *the dog chased the black cat*, the content visits are *chase → black → cat → dog*. Returning from *cat* completes the object *black cat*. At that subtree boundary, apply the pending *chase* to the object and carry *chase the black cat* as the condition for visiting *dog*. This partial application happens between the two children. The operator visits alone do not record it. STM supplies the pending operator, the child roles and the return point. A surface tree with subject on the left and VP on the right must follow these roles for comprehension; reading the words in order serves a different purpose. Determiners are omitted from this trace.

The [run-loop traversal](../ModelLoop.md#expected-stm-traversal-for-comprehension) specifies the timing. For *brighten(lamp)*, the first `think()` presents *brighten*. One `cognize()` commits its selection of predictor nodes. That graph pump supplies the unit delay. Release that cue, present *lamp* with the next `think()`, and run `cognize()` again. The expected readout at the basic level is the selected lamp brightening, with its neighbor steady. Replacing *brighten* with *dim* should reverse the change at the same lamp. This is the acceptance criterion for execution from STM. The [STM prediction test](../../test/test_item13_stm_prediction.py) writes the noun and cue to a binary STM node. The shared predictor reads the VP from one child and gates its hidden units before predicting from the other child’s own bank activations. Training withholds dimming at the middle lamp. The test checks identity and intensity on both lanes at new starting intensities. Forcing all units on or all off abolishes the verb difference even though the verb remains recognizable in the observed bank. This checks a supplied completed node. Execution from an utterance through successive focus rounds and top-down percept reconstruction remains open.

**Integration with item 1.4’s single loop.** The STM tree is the source of the application order. The chooser’s existing prefix reader visits the VP before the subject for `change`, the verb before the object for `verb`, and the modifier before its head for `modifier`. Nodes keep their original formal child roles for binding, reconstruction and surface generation. This first step orders the node rows. The chooser currently pools those rows by attention; permutation alone does not teach it to run a transition. The subsequent conditioning step belongs in the same loop and must retain the pending operator through a child’s evaluation. Check its predicted field separately from the chooser’s structural read. [Single-loop handoff](handoff/2026-12-04-item1-4-handoff.md) · [STM reader](../../bin/TreeRead.py)

A unary with fixed semantics follows the same schedule. For Sigma4 negation the operand enters the conditioned pass with evidence `(f, a)` and leaves with `(a, f)`. Raising the operator on its conditioning cycle concerns the representation that controls the next update. The operand can stay at its original conceptual order, and event time can stay fixed during both updates.

### Temporal chunking and refinement at one look

The observations *dim at T0* and *bright at T1* form an example of brightening
when they belong to one lamp. In this proposal the expectation network learns
that temporal relation. Within each observation the noun hierarchy can pool
evidence and refine which lamp is attended. This keeps order and time as
independent axes. The earlier unit-delay design is described in
[Events over time](2026-11-23-item1-4-verbs-in-the-field.md#52-an-event-is-a-whole-over-when-by-the-same-layers).

The order of binding and pooling matters. Two steady lamps, one dim and one
bright, supply *dim somewhere before* and *bright somewhere now*. Chunking
within each lamp's history before pooling across lamps preserves the
distinction from a lamp actually brightening. This gives a control for
recognition. For prediction the later percept is withheld, so the transition
must contribute to an expectation from the initial state and process cue.

## How adjectives and adverbs modify their heads

In *the green lamp slowly brightened*, recognize *green* first and let its activation condition the Π–Σ path through which *lamp* will be read. Read the resulting NP at each candidate occurrence. A green screen beside a white lamp supplies the noun and color separately and should leave little support for *green lamp*. An intersective reading can emerge from this conditioned application. A modifier such as *large* can also depend on the noun, so a large mouse and a large elephant can occupy very different ranges. The example requires the learned operator to preserve both evidence lanes.

A manner adverb transforms the process cue before the predictor uses it. Write the cue as `g(v, manner)`. In a simple rate model on a local intensity chart, a shared *slowly* operation maps an ordinary transition `F` to `x + α(F(x) − x)` for `0 < α < 1` at a fixed interval. It reduces the magnitude of both brightening and dimming while preserving their directions. This supplies a transfer test across verbs. Other manners can select different components or intermediate phases. A likelihood modal instead reads the evidence for the constituent in its scope. *Possibly brightened* and *slowly brightened* therefore make different predictions even when both attach to a VP.


An adjective conditions the selection of a participant within one observation.
With two lamps present, *lamp* fits both and *bright lamp* can pick out one.
Reconstructing an independently indicated participant at T0 supplies a learning
signal. Vary the lamps' positions and show bright and dim examples across
several noun kinds. A cue that improves selection across kinds can acquire
the function of an adjective.

A manner adverb conditions the verb's prediction for the selected participant.
At a fixed starting intensity and elapsed time, *brightened slowly* predicts
less increase than *brightened quickly*. For *dimmed slowly* the smaller
change has the opposite sign. Training against the later observed symbols
across both directions can teach *slowly* as a modification of the transition.
If the observations have the same endpoints, rate requires the elapsed time
or an intermediate observation as evidence.

The role of a modifier can be learned from which use of its cue improves
grounded reconstruction or prediction. The model needs exposure to crossed
examples: varying the adjective at fixed noun and the adverb at fixed verb,
then testing a familiar modifier with a held-out noun or verb. Word-class
labels are unnecessary for this comparison.

## What each operator contributes to the extension

An extension answers a question about a particular intension. For *hurt* alone, which changes in a participant fit the process? For *you hurt me*, which changes fit with the addressee as agent and the speaker as patient? The same descent can serve both. The composed intension determines whose change the field describes. The NP/VP proposal gives an independent check on this binding during a System 1 pump, using the later symbols of the selected participant. [NP and VP learning](#automatic-application-during-a-system-1-pump)

The following are the intended readings of the result for the operator families in the grammar. The names identify the grammatical operations. On the one-loop trial branch the operators read their operands in place from STM and conceptual activation. [Grammar inventory](../../data/complete.grammar) · [One-loop operator ruling](2026-11-23-item1-4-verbs-in-the-field.md#917519-what-an-operators-arguments-are-for-alec-2026-12-04) · [Current extension behaviour](../Extend.md#what-each-operators-extend-does)

| Operators | What to look for after applying the operator |
| --- | --- |
| `interpret`, `sign`, `name`, `bind` | *“Lamp” has four letters* picks out the sign. *The lamp brightened* picks out its referent. `bind` selects an accessible identity. `name` reads a word for the selected content. |
| `lift`, `lower`, determiners, `intersection`, `union` | Read the resulting kind, generic member, selected identity or set at the chosen order. An explicit intersection reads support common to its operands at the same occurrence. Shared descent can then reach their parts several orders below. |
| `compound`, `modifier`, `marker`, `preposition`, `verb`, `change` | Read the restriction or change at its head. *The lamp on the desk brightened slowly* selects the lamp by its relation to the desk. The manner modifies that lamp’s transition. A tense marker locates the transition in time. |
| `part`, `whole`, `implies`, `ask` | Keep the two ends of the relation in their roles. In *what is part of the lamp?* the whole is bound and the part is open. Extending the question supplies constraints for recall. A recalled answer can fill the open role. |
| `not` (Sigma4 `negate`), `non`, likelihood modals, `measure` | Read or transform the two evidence lanes of the scoped constituent. `non` withholds both lanes. A lexical modal conditions a learned transformation of the open evidence. Only `measure` collapses the pair. |
| `add`, `subtract`, `multiply`, `divide` | Compute in conceptual space. For *two plus three*, the result to extend is the concept of five. Inferring five objects at a particular location would also require a grounded collection there. |
| `surface`, `swap` | Surface attachment keeps the content of the head and the marker needed for generation. `swap` exchanges the two constituent positions. A later role-sensitive operation must read the new order, even if the same concepts remain active. |

A thought operation can use the resulting field. For example, `query` searches LTM with the composed description. `exist` assesses evidence. For a parthood judgment, `imagine` projects an STM entry to the attended sensory buffer and `conceptualize` reads that field through the basic-level Sigma. Learning to answer the comparison in the sentence loop remains an experiment. `infer`, `inferBackward` and `intuit` supply content for a further step. Applying `define` in thought writes two directed relations in STM. Extending an idea about a definition is a separate act from executing it. Likewise, the PartSpace rules (`stop`, `boundary`, `uniform`, `synthesize`), `attend` and the delimiter operators determine what is available to interpret. The trial’s `next` selects where to read in STM, `act` emits a prepared result, and `done` ends the loop. Their effects can be checked at the place each operation acts. [Tools of thought](../Reasoning.md#the-tools-of-thought) · [One-stage grammar](2026-12-03-item1-4-single-stage-grammar.md#31-one-loop-one-menu)

## What an M0 must preserve

**Learn the modal as a verb.** External Merge combines a modal expression with its scoped constituent. The modal takes one content argument. Its learned concept conditions the forward Π–Σ application to the constituent’s open evidence. The resulting activation can condition further thought. Train both the phrase cue and its action on grounded contrasts involving *necessary*, *impossible*, *possible* and *unknown*. A modal subspace is a hypothesis: test whether a familiar cue transfers to held-out predicates and retains its scope inside a larger clause. Whether its learned map is unitary in the mathematical sense requires a choice of coordinates and a norm-preservation test. Unary application alone specifies only its arity.

The [modal VP transfer tests](../../test/test_item13_modal_vp.py) exercise the shared predictor on a predicate withheld during training. A bound operand carries its address even when its evidence is `(0, 0)`. The selected process learns both a linear map on the two lanes and an offset at that address. This lets a cue respond to missing evidence for an identified event. No lexical class or ordering enters the predictor. In the STM test, exchanging the lanes reverses the necessary/impossible judgments. Measuring first gives conflict and missing evidence the same reading. A second test reads the four written cues with taught words and demonstrated grammar. It supplies the two events' testimony at the operand, calibrates on *rings*, and reads judgments on *sings*. Extracting testimony from connected prose and learning a geometry among the cues remain separate experiments.

**Keep evidence open through thought.** In *possibly you hurt me*, first bind the addressee and speaker to their roles in the event within the modal’s scope. A well-formed reading can describe an unlikely event. Its plausibility can inform attention or comparison while evidence for and against stays available. Selecting that reading supplies no final truth verdict. No additional fixed plausibility weight is prescribed here. Keep `negate()` as the lane exchange and `measure()` as the explicit reduction. As a control, (0.8, 0.8) and (0, 0) both measure to zero. Any learned modal that distinguishes conflict from missing evidence must have access to the pair before measurement. [Sigma4 evidence diagnostics](2026-12-02-item1-3-sigma4.md#33a-modal-operators-for-likelihood)

**Close semantic memory with a measurement.** At the semantic write boundary, call `measure()` on the completed M0’s evidence and store the idea with its resulting signed trust in the existing LTM format. Measuring the row’s trust leaves its content address usable for recall. Earlier subexpressions stay open during thought. A subsequent semantic read can recover the measured claim; zero trust alone cannot distinguish the two histories above. [M0 writer and reader](../../bin/Memory.py)

**Reopen an episode by replay.** An episodic trace could retain the words in order and, where available, the referents, speaker and perceptual context that grounded them. Replaying the episode can build a fresh tree and assess its constituents again. Identical words spoken by different people can yield different bindings, and learning since the episode may change its reading. Test semantic recall and episodic replay separately after clearing STM. The former should return the measured claim. For the latter, compare word-only cues with grounded episodes and check who hurt whom and where the conflicting evidence arose. Episodic support for this reconstruction remains to be demonstrated.

## First comparison

Teach *brightened* and *dimmed* across several identifiable objects, reserving
one familiar noun–verb pairing. Match the initial intensities for the two
verbs. On the held-out pairing, read the NP and initial state once, vary the
verb cue, and compare each prediction with the corresponding later percept.
For recognition, present the observed transition and score both verb cues.
Include a scene where a nearby screen brightens while the named lamp stays steady.
Score both the change in intensity and recovery of the participant's identity.
Shuffling the verb cues provides a check on whether the network learned to use
the verb. Then hold the noun and verb fixed, vary the lamp's surroundings, and
score the lamp's change and the wall's change separately. This checks what the
verb contributes locally and what the model can predict elsewhere in the field.

For System 1, cue one of two lamps and one of the two processes, then run the
ordinary pump with the later percept withheld. Read the predicted symbol
activations for intensity at the two lamp locations, before any
grammatical compose or learned sentence readout. Swapping the selected lamp
should move the predicted change; swapping *brightened* for *dimmed* should
reverse its direction. Either cue alone should leave the missing information
unresolved in this matched test.

### Two-pass lamp experiment

The recurrent lamp experiment (`test_item13_recurrent_lamps.py`, removed 2026-12-21) uses
one existing Π–Σ stage twice with shared weights at both lamp locations. The
first pass receives the verb cue. The second receives its output, the selected
participant, and both lamps’ initial intensities. The later percept supplies
the training target. Training withholds *dim the second lamp* across all nine
initial scenes. With that pairing held out, the mean absolute error on each
intensity lane was below 0.027 at the selected lamp and below 0.003 at its
neighbor (CPU, seed 13). Swapping the verb changed predicted support at the
selected lamp by 0.487 against a target difference of 0.500. Clearing feedback
made the two verb predictions identical. Swapping the selected participant
moved the predicted decrease to the other lamp.

The experiment supplies the binding and shares weights across locations by
construction. Its intensity targets use complementary evidence lanes. Learning
the binding, distinguishing conflict from missing evidence, and obtaining the
same effect through the ordinary STM/expectation loop remain separate tests.


## Implementation and verification on item1-3

The order-zero symbol predictor reads the subject and VP from the completed
STM application. Its first forward pass on the VP gates the subject on the
second pass. Higher orders still use their ordinary expectation. The STM
test varies the two operands while keeping the pooled field fixed. Learned
transfer through the complete sentence parser is a separate experiment.

Grammatical `not` exchanges the two evidence lanes. Grammatical `measure`
reduces them on its parent node and leaves its child’s evidence available
in STM. Writing the semantic clause root to LTM0 measures its trust once.
The flat episodic entry retains the strongest individual evidence lanes up to its capacity. A durable clause test reloads the stored tensors for three histories of one idea. Neither and both have zero semantic trust, while the episodic read recovers the two opposed witnesses when both slots were available. The asymmetric pair `(.8, .5)` reads back as semantic trust `.5` and as its original pair from the episode. This test supplies the referent and reads the retained rows directly. [Durable clause test](../../test/test_item13_modal_vp.py)
When `architecture.ideaTransitions` and symbol prediction are enabled,
training samples retained directed LTM1 links between ideas.

Symbols have physical row addresses along the positive subjective Z-axis.
The common location registry can encode and decode these addresses for
spatial queries. Symbol expectation identifies symbols by their bank keys.
A word occurrence keeps its own perceptual location.

The developmental course includes a modal evidence lesson with two events
per context. The train, validation and test sets use different predicates.
Changing which event a question names can change its answer under identical
testimony. Passing the corpus construction test checks its labels and split.
Learning this distinction requires evaluating a trained checkpoint.

The education model enables linked-idea replay. A replayed M0 supplies
its named symbols and their two lanes. The shared predictor reads the
activated symbols at each order. An unnamed M0 can supply its stored
point at order zero. During sequence recall each predicted field supplies
the input to the next pass. The [sequence test](../../test/test_item13_sequence_learning.py)
trains A→B and B→C in separate replay pairs. Starting with A alone,
it recovers B on the against lane and then C on the for lane. This
experiment supplies symbol identities and a two-step recall horizon.

The December 4 CPU education run stopped at the held-out segmentation
lesson. The boundary learner separated the space in *Add All* and also
split letters within *After*. The runner therefore produced no checkpoint
for assessing the learned modal vocabulary or comparing the four profiles.

### Word–object prediction from successive openings

A word and an image presented separately can occupy consecutive openings
without ever becoming consecutive arrivals in the grammatical STM. On
item1-3, the shared symbol predictor also reads the existing conceptual
unit delay at look zero. The source is the previous opening and the
target is the current opening at the same stream's native bank addresses.
At each opening, the symbol Pi reads the delayed concept field with its
current membership weights. A multi-member symbol contributes its product
on each routed lane. A symbol holding only its principal passes that
concept's two lanes through.
The two evidence lanes supply independent likelihood targets. The kept
sentence charges this loss once. A stream without a previous observation,
an empty arrival, and padding supply no target.

The [two-pair experiment](../../test/test_item13_opening_transitions.py)
presents the words *two* and *five* and the pixel intensities 50/255 and
125/255. After both pairs have been presented in both directions, the
experiment trains the predictor on the four recorded transitions for
1,200 optimizer steps. Fresh presentations of the same cues are used for
scoring. All four predicted fields were closest to the corresponding
observed partner field. This measures recall of those particular fields.
The [ordinary six-round naming lesson](../../test/test_item14_meta_concept.py)
also requires the intensity to elicit the word and interpretation of the
word to return the intensity. That criterion remains unmet.

### Order-zero sequence replay and consolidation

A consolidation caller can request `model.sequence_replay_loss(batch_size=n)`
after clearing working memory. It stages the current symbol identities and
orders, follows durable occurrence-to-occurrence M1 links, and returns the
predictor loss for the caller's optimizer. End the stream between episodes.
An unlinked physical neighbor supplies no target. Ordinary training still
uses the same replay loss at its existing schedule. When 1.35 owns the
schedule, move that call to consolidation so each replay is charged once.

The sequence experiment includes twelve consecutive order-zero occurrences
with alternating evidence poles and eight occurrences with a repeated
symbol. Recall starts from one cue. Each step receives the previous
predicted field. These are tests of temporal prediction. Forming a new
order-zero unit for a subsequence during consolidation has a stronger
criterion: the retained unit must preserve the different prefixes of
P–B–A–C and Q–B–A–D across their shared B–A, and suppressing that unit
must remove the exit preference. That is still an integration experiment.

### Assessment

Run `python bin/Assessment.py --model data/Erasmus.xml --checkpoint PATH
--synthetic-seed 19 --math --examples 4` on one line. The seed selects a
consistent cast for all measured sentence frames, echo locations and the
order of the finite truth tables. The numeric XOR row requires its
two-input numeric stem. The math report samples questions from the nine
arithmetic grades and presents the same personality comparison questions
to each model. Its separate number probe uses the naming lesson scale of
25 intensity levels per unit. The model receives either a word or one
pixel and both the word and intensity outputs are scored from that reading.

### Procedural math teacher

Run `python bin/SyntheticMath.py --model data/Basic.xml --save student.ckpt`.
The model's existing `teacher.teach_math(model)` trains on sentences,
premises, feelings and pixel collections generated from a grammar and a
seed. Number names first accompany felt values. In the addition lesson a
pair can appear as a verbal sum, a sum over bound names, two collections
in one scene, or a request to draw the result. The drawing is a row of
emitted tally marks in brackets. Each occupied input location counts as
one object. Positions and brightness vary between presentations.

The teacher first gives the established 19-word echo assessment. A student
who misses it first learns to separate generated word pairs at spaces,
periods and question marks. The reader learns from recurring words in
changing pairs and must recover the boundaries of unseen pairs. The
teacher then repeats generated words for concept formation and practices
bare echo with the lesson grammar and the student's ordinary grammar.
The practiced words and the 19 chart words receive separate scores.

Use `Assessment.py --abilities` to compare bare number-word echo,
feeling-to-word naming, word-to-feeling production and following a spoken
instruction on the same sampled quantities. Each result records the
checkpoint's assessed age and its own score. The 1.0 chart row measures
single-word echo. The other three skills have no calibrated target ages.

The course checks its earlier stages before advancing, and teaches the
first stage that failed. `--facts` controls the sampled facts per stage
and `--rounds` bounds teaching attempts per stage. A final exam uses a
separate split. Completing the full course also requires passing the
independent arithmetic grades in Assessment. Addition holds out unordered operand pairs in all its
presentations and also excludes them from training chains. The test
sample includes two plus three. `Assessment.py --teacher-exam --model
data/Basic.xml --checkpoint student.ckpt` runs the generated exam on a
saved student. The score describes performance on the sampled problems.
High-school topics include linear equations, integer right triangles
and factorizable quadratics. The established age chart retains its own
criteria.
