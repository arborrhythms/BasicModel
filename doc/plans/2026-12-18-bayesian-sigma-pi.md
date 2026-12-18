# Tentative Bayesian Sigma/Pi

**Item 0.5 research proposal, 2026-12-18. Decision pending.** First build a
small reference calculation and test it by exhaustive enumeration. This
proposal changes no runtime behavior, checkpoint, XML default or age criterion.

Can one learned joint distribution explain a located observation on ascent,
predict a missing observation on descent, and tell Attention where looking
would reduce uncertainty? Compare against the [shared signed operator](2026-12-17-unified-sigma-pi.md)
within [one pump](2026-12-16-single-pump-cognition.md). Coordinate with the
[tentative local learning plan](2026-12-17-local-learning.md). Retain the
current inverse and Optimizer while testing this hypothesis.

## One joint event, two readings

Let A be the concept and B an observation, each with a finite set of
alternatives. For example, A could distinguish a doorway, a window and
another opening. B could describe the position of a sill. Keep the event's
content, location and time together. An unobserved location has to be
marginalized over its admissible values.

Store a nonnegative joint table J with unit total mass. Its row and column
sums are the prior frequencies a and b. In column-vector convention,

    J[i,j] = P(A=i | B=j) b[j] = P(B=j | A=i) a[i]
    W = J diag(b)⁻¹                   R = Jᵀ diag(a)⁻¹
    W diag(b) = J = diag(a) Rᵀ       W b = a, R a = b

Restrict reciprocals to positive marginals. A zero-mass conditioning event
has no defined conditional. Return its validity mask and record an unsupported
query. Never create probability on a forbidden edge. Use explicit prior
counts on legal edges if unseen alternatives need positive support.

For a likelihood vector L[j] = P(observation | B=j), conditional independence
of the observation and A given B gives the posterior normalize(J L).
Equivalently, apply W to normalize(b ⊙ L). Multiplying by b again counts
the prior twice. A member identifies a possible input. Its membership
strength, prior frequency and current posterior have different meanings.

R predicts B given A. It can be many-to-one and need not undo W. If two
observations equally often produce the same concept, reverse should predict
both alternatives with probability one half. Compare that prediction with
algebraic reconstruction separately. A low-rank representation is acceptable
only if it preserves support, nonnegativity and the two marginal identities.
No factorization is required to reverse a normalized joint table.

## Four-valued evidence and Attention

For each located proposition define two indicators F and G for evidence
for and against it. Store the joint state as a categorical variable. For
lane marginals f and g and overlap d = P(F=1,G=1), its masses are

| Evidence state | Mass | Same corner as an attentional request |
|---|---:|---|
| Neither | 1 − f − g + d | Neither pole requested |
| For only | f − d | Seek support |
| Against only | g − d | Seek counterevidence |
| Both, disputed | d | Open to either kind of evidence |

Require max(0, f + g − 1) ≤ d ≤ min(f, g). Two lanes alone lose d.
For example, equal mixtures of neither and both, or of for-only and
against-only, each return (0.5, 0.5). Keep the four masses internally
where the distinction matters. Test a 4 × 4 joint table between two such
variables. Do not normalize the two lanes against one another or assume
independence. The probability a proposition is true would require a model
of how reliable the evidence sources are.

The selecting `.state` records a perspective. It may change while the
same event stays in view. A request open to both poles supplies no evidence
that the event is disputed. Distinguish a missing observation (likelihood
one for every alternative) from an observation of neither kind of evidence.
A return from imagination alone cannot certify a new observation.

With additive rewards q for each kind of evidence, expected utility is
q⁺ f + q⁻ g. Equal unit rewards recover the current sum of lane activities
if calibrated. A single reward for finding either kind gives f + g − d.
For an optional information-seeking policy, score a look by the expected
drop in posterior entropy over the question of interest, less its cost.
Use only predicted outcomes when choosing. Keep the existing chooser as
a control and compare realized improvement at equal observation budgets.

## Sigma and Pi in a complete pump

Begin with a finite acyclic circuit over a single encounter. Condition
on past state. Unroll recurrent dependencies across explicitly dated events.

1. **Leaves.** Report likelihoods of the sensory data given each state.
   Preserve the observation separately from its attentional gain. If selection
   depends on the hidden state, include the sampling process in the model.
2. **Pi.** Multiply independent factors conditional on their common context.
   In log coordinates add their log likelihoods. An impossible factor has
   log value negative infinity. Mask absent inputs before reduction. A learned
   fractional exponent needs an explicit normalized probability model before
   its product can be interpreted as a likelihood.
3. **Sigma.** Mix normalized children over the same observed variables with
   nonnegative mixture probabilities summing to one per parent. Use log-sum-exp
   in the log chart. A local mixture likelihood becomes a posterior only
   after context and normalization. The row normalization here corresponds
   to choosing children given a parent, the direction of R above.
4. **Reverse.** In a tree, send each child the outside context, excluding
   that child's incoming evidence. At Sigma multiply by the branch weight.
   At Pi multiply by the other children's messages. Compute sibling products
   without division by zero. Sum contributions from mutually exclusive uses
   of a shared subcircuit. Normalize inside times outside for state beliefs
   at a variable cut. An internal node's visitation probability is a separate
   quantity. Never feed the same likelihood back as fresh evidence.
5. **Action and time.** Attention may select a concept for STM or commit a
   motor action. The next ascent receives the accepted action as proprioception.
   Prediction and observation must retain their distinct provenance.

A single up/down pass is an exactness claim only for the validated circuit.
For a general graph, pairwise conditionals with matching frequencies alone
do not guarantee a consistent global joint distribution.

## Overlapping constituents

Give every observed variable a scope identifier grounded in a particular
source, location and time. Reusing a concept type across two occurrences
does not by itself identify the observations. Two routes to the same
observation must share its identifier.

A face and a head can both include the same eyes. If the only observation
has likelihood ratio 3 and prior odds are 1, the posterior is 3/4. Naively
multiplying both routes gives 9/10. Two genuinely independent observations
with that ratio should give 9/10. Require both tests.

- At publication check equal scopes across a mixture and disjoint scopes
  across ordinary product children. Reuse shared computations under alternative
  hypotheses without multiplying their evidence together.
- When two factors share a variable S, assign its observation once. For
  observations X and Y independent given S and H, compute
  Σₛ P(s | H) Lₛ(s) P(X | s,H) P(Y | s,H). If independence fails, supply
  a joint factor or an explicit decomposition covering the dependency.
- Bound the size of shared-variable tables. Reject unsupported exact layouts
  before publication. Report approximate experiments separately. Deduplicating
  identical addresses cannot fix arbitrary statistical dependence.

See [Choi, Vergari and Van den Broeck on probabilistic circuits](https://yoojungchoi.github.io/files/ProbCirc20.pdf)
for the structural conditions behind these queries.

## Local learning without a derivative tape

For a visited mixture i with weights w and child likelihoods L, compute
responsibility rᵢⱼ = wᵢⱼ Lⱼ / Σₖ wᵢₖ Lₖ. Multiply by the posterior
probability of reaching i from the root. An unreachable branch contributes
zero counts. All-zero root likelihood is an unsupported observation.
At Pi each required child receives the parent flow. Count a shared observed
event once per explanation. For a latent joint table accumulate expected
pair counts, including correlated states, rather than an outer product of
posterior marginals.

Accumulate sufficient statistics on device for a frozen brick version.
For an initial stationary test add expected counts to cumulative counts
and normalize with fixed legal pseudocounts. Derive both directions from
the same updated table. Share parameters consistently across tied uses.
Publish once at a sound break. A failed brick and a frozen assessment
must leave the distribution unchanged. Restore counts and version on resume.

Compare batch expectation maximization with online updates. Forgetting and
hard Viterbi counts are separate experiments. Local updates still need
outside context for global credit. They do not establish that the chooser,
motor system or all other predictors can retire gradient training.

## Viterbi and the meaning of MAP

Use the same factors for two different queries.

| Query | Combine alternatives | Return |
|---|---|---|
| Evidence and marginals | Sum | Normalizer and posterior uncertainty |
| Best complete derivation | Max with backpointers | One globally consistent assignment on a valid factorization |

For a chain, keep the best predecessor score for every sufficient state,
add log transition and emission probabilities, and trace back from the best
terminal state. For a tree, retain the joint choices of children conditional
on each parent. A greedy sequence of local winners can lose the best path.
Carry boundary scores across bricks for unfinished episodes. A local
learning cut must not discard alternative paths needed by the recurrence.

The existing Bellman cost corresponds to MAP only if it represents the
negative log of the specified joint model up to path-independent constants.
Action rewards, costs and length penalties need separate justification.

If two paths yield answer A with masses 0.30 and 0.30 and another yields B
with mass 0.40, Viterbi selects the path for B while the MAP answer is A.
Sum out nuisance paths before maximizing the answer unless a structural
guarantee makes the two queries equivalent. See [Choi et al. on marginal MAP](https://proceedings.mlr.press/v151/choi22b/choi22b.pdf).

## Item 0.5 decision gates

1. Enumerate a small four-state tree and a graph with a shared observation.
   Compare each marginal, reverse conditional, expected edge count, best path
   and answer probability with the reference. Include impossible evidence,
   missing data, ties and the two counterexamples above.
2. Verify one update against exact expected counts and compare uninterrupted
   with checkpoint-resumed learning. Test delayed evidence that reverses the
   preferred path across a brick boundary. Verify invariance to repeating
   an unchanged request without a fresh observation.
3. Compare the current pump and prototype on held-out prediction log loss,
   calibration, reconstruction, reading, reciprocal naming and reload-certified
   age ≥ 1.00. Test whether a predicted informative look improves inference
   over equally costly alternatives without using the answer.
4. Profile the entire training brick and consolidation on ArborStudio MPS
   bf16. Report eager and Inductor time, throughput, peak driver memory,
   active work and time to criterion. Preserve 0 / 1 / 0 host reads,
   zero steady captures, zero solves and the 10.66 GiB ceiling.

Keep this tentative until the exactness tests pass and the prototype
demonstrates useful predictive performance and reproducible end-to-end
speedups without skill regression. Make separate decisions about Bayesian
prediction, attention policy and optimizer retirement.
