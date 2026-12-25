# Which operator seats can execute a Σ/Π instruction?

[Item 0.9](../../todo.md) · [Ruling 6](2026-12-23-attention-replaces-language-space.md#5-design-rulings-alec-2026-12-23)

**Start with pole exchange, pass-through, mean and product. Keep the
operator inputs until a paired ablation shows the same instruction is
available at the same tick.** An order-2 row names an operation. Its
existence alone does not implement the operation.

## Scope and test

[PartsOfSpeech.order_reservations](../../bin/PartsOfSpeech.py) counts
non-predicate thought identities at order 0, formal inputs and outputs
at order 1, and distinct upward operation names at order 2.
`complete.grammar` reserves 13, 93 and 36 respectively. Across all seven
shipped grammars there are 47 distinct upward names and 23 thought
identities. Some names occur on both faces. A thought predicate with a
declared identity does not consume another order-0 seat. Generate faces
reuse the rule contract. Pump controls such as `enqueue` do not acquire
an order-2 seat merely by being in the menu.

[PartsOfSpeech.observe_seat](../../bin/PartsOfSpeech.py) records argument
membership. [GraphTree.highlight](../../bin/GraphTree.py) lights addresses.
[WffCompiler.evaluate](../../bin/WffCompiler.py) reads operator codes and
also handles negation and binding explicitly. None of these facts proves
that in-order traversal alone selects and executes each rule.

The following is an implementation feasibility assessment. Assume fixed
ports, a bounded number of ascent/descent passes, weighted sums, products
and routing of explicit evidence poles. The **Direct** cases have a
construction on the stated inputs. **Hybrid** cases require an additional
primitive or stateful step for the full contract. **External** cases
belong to control or memory. These judgments concern exact semantics
with the current primitives, not universal approximation.

## Upward operations at order 2

| Names | Class | Construction or missing operation |
|---|---|---|
| `not` | Direct | Complement the bounded form with `1-v` and cross the For and Against wires; retain scope. |
| `is`, `is_not` | Direct | Products and sums of independent OA/FA poles give parallel/crossed alignment; IS NOT also complements the form. |
| `measure_rel`, `measure_lp`, `collapse` | Hybrid | K3/LP require min/max subtraction or addition; Boolean collapse needs comparison and oriented tie bias. Retain the source node and syntax. |
| `project` | Hybrid | Score each pole separately, then mask by order and select occupied neighbors. |
| `null` | Direct | Unit-weight copy of the operand. |
| `sum` | Direct | Weight the two inputs by one half each in their common chart. |
| `product` | Direct | Multiply corresponding coordinates with unit exponents. |
| `non` | Hybrid | Zero both poles while retaining a marked witness. Muting the poles alone loses the distinction from absence. |
| `symbolize`, `interpret`, `sign` | Hybrid | Route a known carrier. Choosing a lexical address, dereferencing it or opening the percept at a kept site requires a lookup and provenance. |
| `pending`, `marker` | Hybrid | Copy the value or mix learned candidates. Track the open role and the chosen grammatical identity in STM. |
| `lift`, `lower` | Hybrid | Route between adjacent orders with a selected kernel. Check the typed inventory and address. Unary `lower_unary` and binary determiner selection share the surface name. |
| `surface`, `preposition` | Hybrid | Route the designated semantic head. Preserve the marker, operand roles and phrase span separately. |
| `change`, `verb`, `modifier` | Hybrid | A selected Σ transform can mix the value. Selecting the lexical slice and preserving ordered arguments or delayed state requires the surrounding reader. |
| `synthesize` | Hybrid | Addition in the internal chart needs the native chart conversion and its inverse. |
| `add`, `subtract`, `multiply`, `divide` | Hybrid | Sums and products cover parts of the arithmetic. Preserve chart conversion, subtraction polarity and the domain of division. A raw product does not implement chart multiplication. |
| `intersection`, `union` | Hybrid | Require the lattice comparison or radial selection. Keep each operand's descent separate. A probabilistic sum cannot substitute for lattice join. |
| `conjunction`, `disjunction` | Hybrid | A probabilistic sum can use complementary products. Evidence meet requires min/max, and the form faces also bind or normalize codes. |
| `part`, `whole` | Hybrid | Reverse the two roles for whole. Compare aligned containment evidence and retain the relation witness. These are distinct from traversing parts and wholes. |
| `overlap`, `underlap`, `complement`, `connected` | Hybrid | Multiply aligned support only after retrieving the two extensions. The relation test needs its own witness, exclusion or boundary conditions. |
| `equal`, `internalIdentity`, `externalIdentity`, `referentialIdentity` | Hybrid | Products can compare evidence. The relevant equality also depends on the domain, object address or identity chain. |
| `implies`, `define` | Hybrid | A mean can carry the two inputs. Closing an oriented implication retains both operands and their roles. |
| `measure` | Hybrid | Pole differences can be represented as opposing contributions. Collapse and chart-specific selection require a separate decision. |
| `swap` | External | A permutation of wires is easy. The instruction actually edits ordered STM addresses and produces two results. |
| `bind` | External | Score candidates with Σ/Π. Reserving a seat, publishing the occurrence and settling its identity links are MTM transactions. |

See [Language](../../bin/Language.py), [Interpret](../../bin/Interpret.py)
and [OrderContract](../../bin/OrderContract.py) for the distinct faces and
type checks. Direct classification covers forward evaluation only. For
example, recovering both unknown arguments of a mean requires a search.

## Thought identities

This inventory includes canonical semantic IDs even where the predicate
already supplies the identity. For example, the reversed `whole` form
uses the thought family `part`.

| Names | Class | Construction or missing operation |
|---|---|---|
| `not` | Direct | Exchange the evidence poles of the supplied operand. |
| `non`, `measure`, `gain`, `isTrue` | Hybrid | Read or combine the poles. Withholding, collapse, a clipped norm or the final truth decision needs its own rule. |
| `part`, `equal`, `isPart`, `isEqual`, `internalIdentity`, `externalIdentity`, `referentialIdentity` | Hybrid | Compare aligned values after resolving the relevant order, witness and referent. |
| `exist`, `boundary`, `implies` | Hybrid | The numeric contribution depends on a grounded read, a boundary operation or retained clause roles. |
| `bind`, `recall`, `infer`, `intuit`, `act` | External | Identity publication, addressed recall, proof search, intuition and production all have effects beyond a field transform. |
| `is-a`, `has-a`, `define` | External | Named predicates need their reference and relation registry. A numeric activation alone cannot assert the fact. |

[ThoughtFaces](../../bin/ThoughtFaces.py) and the
[grammar declarations](../../data/complete.grammar) distinguish computing
evidence from retaining or issuing a result.

## Seat decisions

Keep the direct candidates for a paired traversal experiment. For each
hybrid seat, require an identified consumer of its score and a separate
owner for the missing step. Reopen its placement if the score has no
consumer. Review `swap` and `bind` first for removal as **execution**
seats. Preserve any measured argument-class function and migrate saved
addresses before changing reservations. Thought identities remain a
separate inventory. No seat, checkpoint address or proprioceptive input
changes in this audit.

### Direct seat experiment

[Paired tests](../../test/test_item09_operator_seats.py) exercise the
signed singleton rails for `not` and `null` in both directions, the
half-weight Σ for `sum` and unit-exponent Π for `product`. The first two
invert exactly. Exchanging inputs preserves the mean, so a reverse read
needs the operands. The binary product including zero agrees exactly.
For float32 inputs 0.1 and 0.2 the logarithmic product and direct multiply
differ by one representable step. Binary agreement cannot justify replacing
the fractional operation.

Keep `swap` and `bind` in `OperatorTier.THINKING`. A score alone cannot
exchange ordered STM children or reserve and settle an MTM identity.
Reconsider a WFF seat when those effects have an independent owner and
the score has a demonstrated consumer. Retain the proprioceptive inputs.
