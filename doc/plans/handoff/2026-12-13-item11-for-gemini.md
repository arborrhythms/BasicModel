# Gemini handoff for reciprocal word–object learning

Please investigate why a word and its object can be distinguished individually
yet fail to evoke one another. Start from `8007acb13e` on
`codex/item11-mental-age` with `MM_early` and `BASICMODEL_DEVICE=cpu`.

The [shared clock results](../../Testing.md#one-opening-interval-for-words-and-pixels)
show eleven distinct pixel responses at every order after reload. Those
students trained before the correction. At order two only one of eleven
pairs matched in each direction. Train fresh students with the corrected
clock before drawing conclusions about learning.

## 1. Try activation-only Pi at the basic order first

Alec's hypothesis is that the [difference between percept and symbol products](../../Testing.md#concept-formation-with-native-percept-and-scalar-symbol-products)
interferes with association. For unit exponents, test replacing
`(a × b) × (u ⊙ v)` with `a × b` in the basic conjunction, just as
symbols combine by activation. Keep the identities of the participating
channels and both evidence lanes. Trace dense initialization, sparse reads
and the live field separately. Check which coordinates reach the next Pi
through `ConceptEvidence.mux` and `Spaces._field_pi_columns`. Preserve
native percept evidence for recognition and reconstruction.

**Spatial attention must then distinguish simultaneous stimuli.** With two
equally active objects at different places in the same interval, hold the
scene fixed and shift attention from left to right. Verify that the selected
constituents change before pooling destroys their distinction. Swap the
objects, vary distractors and repeat. Test whether a concurrent word binds
selectively to the attended object. A word and a pixel can have different
native spatial addresses. Preserve their shared staged `.when`, keep
`.what`, `.where` and `.when` available for concept formation, and check
that disjoint times and separate streams cannot bind.

## 2. Compare candidates and ordinary participants under equal budgets

Hold placement fixed. Compare unconstrained learning, Pi alone, Sigma
alone and both, applying comparable per-row budgets to full and indexed
participants. Then compare against the current candidate-only option.
Measure legal input mass, active support, influence on the answer,
specialization and reconstruction gradients by order. Include the wide
order-zero Sigma where [candidate normalization lost credit](../../Testing.md#separating-candidate-budgets-from-concept-placement).
Keep candidates seated from initialization and let learning specialize
their receptive fields. Keep normalization opt-in pending evidence.

## 3. Test whether conceptual geometry reflects graded parthood

Hold normalization fixed. Compare placement off, collection by shared
Sigma parents, dispersion by Pi composition differences, and both.
Use unbiased opening evidence and apply moves between sentences. Keep
orders independent and symbols locationless. Compare siblings, unrelated
controls and shared parts with multiple parents. Measure same-order
similarity separately from directed inclusion by degree. Test whether
codes recover known part–whole relations against a traversal oracle and
whether increasing positive evidence is monotone absent explicit negation.
Report any counterexamples involving signed weights or zero factors.

## Evidence to return

Use matched initial states and lesson order within each comparison and
repeat with fresh unseeded students. Start with `bin/probe_word_object.py`
for isolated profiles. Record matched versus mismatched responses at Pi
and Sigma, including bias separately, before practice, after practice and
after reload. Report both directions out of eleven for pixel association
and separately for actual word–intensity answers via
`bin/verify_number_naming.py`. Identify the first stage that loses the
association. Record commands, settings, failures and receipts in
[Testing.md](../../Testing.md). Preserve ordinary objectives and avoid
explicit promotion, answer tables, fixed seeds, skips and xfails.
