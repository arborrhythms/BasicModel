# A shared `extend()` for points in conceptual space

The proposal is to give every grammatical operator its forward and inverse actions on points, and give the conceptual hierarchy one shared operation, `extend(point)`. A noun phrase can supply a single point at any order. A verb can transform that point in its own space. The transformed point has an extension of its own, which the hierarchy expresses by lighting up lower-order concepts down to the basic phenomena. The parse tree supplies the operators, their operands, and their order of application.

For *the unicorn ran*, the computation is `extend(run(unicorn))`. The interesting case is a learner that knows unicorns and has observed other animals running. It can understand its first running unicorn if the composed point lights up motion belonging to this unicorn, with its other properties intact. The ability to produce that extension from a point with no stored concept row is central to the proposal. [Item 1.4, Alec’s formulation](plans/2026-11-23-item1-4-verbs-in-the-field.md#1-alecs-words)

## Extending a dynamically composed point

1. **Learn the operation from changes.** Observations of running are members of the verb’s extension. Current and delayed activity let Π–Not–Σ learn which properties change together in a participant. Across participants, a higher-order verb can generalize the change. The workspace provides a comparison. Its verb action takes a noun point and a verb meaning, and its teacher scores the predicted result against a later reading of the same individual. [Temporal inputs](plans/2026-11-23-item1-4-verbs-in-the-field.md#58-alec-the-last-activations-basic-percepts-as-a-second-field-2026-11-23-his-direction-claude-agrees) · [Verb action](../bin/MeaningKernels.py) · [Later-state comparison](../bin/MemoryState.py)

2. **Apply the verb to one intension.** Bind the unicorn as the runner and apply the learned change at the noun’s order. This gives an idea of *this unicorn running*. Its horn and body come from the noun. The organization of its movement comes from the verb. This calculation requires neither enumerating unicorns nor finding a running episode for this individual.

3. **Let the resulting point drive descent.** One implementation to test is to evaluate the composed coordinates against the learned representations at their order, use the graded responses as the starting activation, and propagate their evidence down the hierarchy. Intermediate orders retain useful structure, such as whose legs are moving. At the basic level the result is a field of phenomenal features with their evidence for and against. An imagined event can use familiar features in a novel arrangement. Its activation alone supplies no observation that the event occurred.

The engineering question in step 3 is how to preserve bindings when a point excites several related concepts. A nearest-row lookup would give two distinct points the same extension whenever they shared a nearest row. The existing field traversal provides a candidate descent once node activations are available. Its `spread` entry takes evidence indexed by nodes, so the mapping from a fresh point to that evidence needs its own demonstration. [Conceptual spread](../bin/ConceptSpread.py)

## Superposition as selection from the active field

The optimistic hypothesis is that one Π–Not–Σ pass with attention open can make the consequences of several candidate operators available at once. Each candidate in a parse would then select a weighted set of nodes **within the same conceptual activation**. Two readings of a noun could share the work of activating its parts, types, and possible changes. Their selections would preserve different bindings and could be scored separately for reconstruction and meaning.

There are two distinct gains to measure. A shared descent could give every composed point the same implementation of `extend()`. A larger saving becomes possible if the field for a *common input* already contains the bound consequences of competing operations. The chooser could then read several alternatives from that one pass. Finding nodes for *unicorn* and *running* shows that both concepts are available. Reading the predicted movement of **this unicorn** from their joint activation would demonstrate the stronger result. Where a selected result feeds a later operator, the parse tree still gives the dependency. The next conceptual turn can batch the resulting points.

## What the existing four forms contribute

Today `compose_extend` builds a constituent’s field from its operands, and `generate_extend` assigns each operand its share of the parent field. A shared `extend()` could serve both directions. Forward composition supplies the result point. Inverse composition supplies candidate operand points and their roles. In the inverse direction, the parse must retain enough information to recover which evidence belonged to each operand. *The dog chased the cat* and *the cat chased the dog* should extend to distinguishable events even though they activate the same animal and verb concepts. [Current extension contract](Extend.md#the-operation) · [Current traversal](../bin/Extension.py)

The name `extend()` also distinguishes this operation from the existing grammatical `lower`. Today `lower` moves a kind down one order and can select a generic member. Extending the resulting point may traverse several orders and illuminate many features. Lowering could supply a step of that descent if it preserves the graded field and the participant bindings. [Current meaning of lower](Extend.md#what-each-operators-extend-does)

## First experiment

Hold out every pairing of one noun with a familiar verb. Give the learner the noun, apply the verb to its point, and extend the result. Compare the predicted change with the held-out later observation, and check a property that should persist. Reverse the participant roles on a transitive example and check the recovered operands. These comparisons test whether descent preserves the information that the four forms carry today.

Then run two candidate verbs on the same starting noun. Compare separate composition and descent with two selections from one shared activation. Measure agreement on the bound participant, the changed features, and the chooser’s preferred derivation. Time the complete training update at the same batch width and compare time to the same held-out accuracy. This distinguishes the value of one shared extension rule from the additional speedup available through operator superposition.
