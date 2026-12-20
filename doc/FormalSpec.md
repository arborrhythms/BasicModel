# BasicModel Formal Specification

Compact mathematical definition of the BasicModel representation: dimensions and wire layout, four-valued truth and mereology, $\Sigma$/$\Pi$ operators, perceptual towers and conceptual orders, spaces and memory strata, and the single-pump cognitive round. Normative execution semantics live in [ModelLoop.md](ModelLoop.md); XML knobs live in [Params.md](Params.md); module ownership lives in [Componentization.md](Componentization.md).

## 1. Dimensions and Wire Layout (`.what`, `.where`, `.when`, `.state`)

Every located representation separates content (`.what`), spatial region (`.where`), temporal onset (`.when`), and optional modal wordline (`.state`). Canonical widths are computed solely in [architecture.py](../bin/architecture.py) from `architecture.whereAxes` (default `3`):

$$
N_{\text{axis}} = 4, \quad
N_{\text{axes}} = 3, \quad
N_{\text{point}} = N_{\text{axis}} N_{\text{axes}} = 12, \quad
N_{\text{where}} = 2 N_{\text{point}} = 24, \quad
N_{\text{when}} = 4, \quad
N_{\text{state}} = 2.
$$

### Two-rung quadrature ladder (`.where` and `.when`)

Both `WhereEncoding` and `WhenStartDurationEncoding` ([Spaces.py](../bin/Spaces.py)) encode a scalar coordinate $u$ onto a pair of unit circles spanning a long (coarse) period $P_{\text{lf}}$ and a short (fine) period $P_{\text{hf}} = P_{\text{lf}} / r$, mapped into $[0,1]^4$:

$$
\phi_{\text{ladder}}(u; P_{\text{lf}}, P_{\text{hf}}) = \frac{1}{2}\!\left(
\begin{bmatrix}
\sin\!\big(\omega_{\text{lf}}(u \bmod P_{\text{lf}})\big) \\
\cos\!\big(\omega_{\text{lf}}(u \bmod P_{\text{lf}})\big) \\
\sin\!\big(\omega_{\text{hf}}(u \bmod P_{\text{hf}})\big) \\
\cos\!\big(\omega_{\text{hf}}(u \bmod P_{\text{hf}})\big)
\end{bmatrix} + \mathbf{1}\right) \in [0, 1]^4,
\qquad
\omega_{\text{lf}} = \frac{2\pi}{P_{\text{lf}}},\;\;
\omega_{\text{hf}} = \frac{2\pi}{P_{\text{hf}}} = r\,\omega_{\text{lf}}.
$$

Power-of-two periods are derived from allocation capacity $C$ via `_ladder_periods(C)`: $P_{\text{lf}} = 2^{\lceil \log_2 \max(256,\; \lfloor 64(C+1)/63 \rfloor + 1) \rceil}$ and $P_{\text{hf}} = \max(256,\; P_{\text{lf}} / 2^{20})$ (default rung ratio $r = 32$ when unconfigured). Decoding centers each band ($\tilde{b} = 2b - 1$), takes $\mathrm{atan2}(\sin, \cos)$ on both rungs, and resolves the fine branch using the coarse phase; an all-zero band is the absent-coordinate sentinel.

**`.where` (2-place region):** an ordered pair of corners $[p_{\text{start}}, p_{\text{end}}]$ with $p_c = (x_c, y_c, z_c) \in \mathbb{R}^{N_{\text{axes}}}$:

$$
\mathbf{r}_{\text{where}}(p_{\text{start}}, p_{\text{end}})
= \Big\Vert_{c \in \{\text{start},\,\text{end}\}}\;
  \Big\Vert_{a=1}^{N_{\text{axes}}}\;
  \phi_{\text{ladder}}(p_{c,a}; P_{\text{lf}}^w, P_{\text{hf}}^w)
\in [0, 1]^{N_{\text{where}}}.
$$

**`.when` (event onset):** single onset clock $s$ with periods from LTM capacity (end/duration and tense magnitude excluded from the muxed band):

$$
\mathbf{t}_{\text{when}}(s) = \phi_{\text{ladder}}(s; P_{\text{lf}}^t, P_{\text{hf}}^t) \in [0, 1]^{N_{\text{when}}}.
$$

**`.state` (modal wordline quadrature):** `StateEncoding` maps discrete ordinate $\theta_i = i / (W - 1) \in [0, 1]$ onto the upper half-circle:

$$
\phi_{\text{state}}(\theta) = \frac{1}{2}\!\left(
\begin{bmatrix}\sin(\pi \theta) \\ \cos(\pi \theta)\end{bmatrix} + \mathbf{1}
\right) \in [0, 1]^{N_{\text{state}}}.
$$

### Muxed row layout

Every coordinate wire carries two evidence lanes `(for, against)` ([BasicPercepts.py](../bin/BasicPercepts.py)). Flattening the trailing lane axis produces `muxed` and `muxed_with_state`:

$$
\mathbf{z} = \Big[\,
\mathbf{x}_{\text{what}} \;\Big\Vert\;
\mathrm{vec}\!\big(\mathbf{r}_{\text{where}}^{\pm}\big) \;\Big\Vert\;
\mathrm{vec}\!\big(\mathbf{t}_{\text{when}}^{\pm}\big)
\;\Big(\Big\Vert\; \mathrm{vec}\!\big(\mathbf{s}_{\text{state}}^{\pm}\big)\Big)
\,\Big],
\qquad
D_{\text{row}} = W + 2 N_{\text{where}} + 2 N_{\text{when}} \;\big(+ 2 N_{\text{state}}\big).
$$

For an interior located row with `whereAxes=3`, the positional band adds $2(24 + 4) = 56$ scalars (or $60$ with `.state`). Higher-order extent membership between located span $[s, e]$ and aperture $[l, h]$ is:

$$
\mathrm{inside} = \mathbb{1}[e > s \land h > l \land s \ge l \land e \le h], \qquad
\mathrm{contains} = \mathbb{1}[e > s \land h > l \land s \le l \land e \ge h].
$$

## 2. Truth Model and Mereology

### Four-valued evidence lanes (catuskoti / tetralemma)

A proposition carries a pair of unsigned evidence poles $e = (e^+, e^-) \in [0, 1]^2$, representing support *for* and *against*:

| Corner | $(e^+, e^-)$ | Signed $v = e^+ - e^-$ | Interpretation |
| --- | :---: | :---: | --- |
| **T** (true) | $(1, 0)$ | $+1$ | Supported, unopposed |
| **F** (false) | $(0, 1)$ | $-1$ | Opposed, unsupported |
| **B** (both) | $(1, 1)$ | $0$ | Conflicting evidence (contradiction) |
| **U** (unknown) | $(0, 0)$ | $0$ | No evidence |

Percepts carry positive presence only, $(p, 0)$: nothing is perceived to be absent. Concepts, fields, and ideas carry both poles. Signed scalars map back to disjoint poles via `signed_lanes` ([Layers.py](../bin/Layers.py)):

$$
v = e^+ - e^- \in [-1, 1], \qquad
\mathrm{lanes}(v) = \big(\max(v, 0),\; \max(-v, 0)\big),
$$

with both lane derivatives kept active at $v = 0$ so zero-initialized nodes can learn in either direction.

### Logical connectives and luminosity

**Affirming negation (`Not`):** swaps poles on paired lanes and negates signed values:

$$
\neg(e^+, e^-) = (e^-, e^+), \qquad \neg v = -v.
$$

**Non-affirming negation (`Non`):** measures the undecided residual (bitonic chart), completing a partition of unity with truth and falsity:

$$
\mathrm{non}(v) = 1 - \big|\mathrm{clip}(v, -1, 1)\big|, \qquad
t + f + \mathrm{non} = 1.
$$

**Pairwise luminosity (`luminosity_op`):** region area penalized by Gaussian kernel overlap $K_\sigma$ times signed disagreement:

$$
\mathcal{L}(x_a, x_b) = \mathrm{clip}\!\Big(
  \min(\sigma^2, 1) - K_\sigma(x_a, x_b)\,|v_a - v_b|,\; -1,\; 1
\Big),
\qquad
v_a = \overline{x_{a,0} - x_{a,1}}.
$$

### Mereology on aligned codes

For aligned codes $a, b \in [0, 1]^d$ ([CodeMereology.py](../bin/CodeMereology.py)):

$$
\mathrm{part}(a, b) \iff \forall k,\; a_k \le b_k, \qquad
\mathrm{proper\_part}(a, b) \iff \mathrm{part}(a, b) \land \neg\,\mathrm{part}(b, a),
$$

$$
\mathrm{deg}(a, b) = \frac{\sum_k \min(a_k, b_k)}{\max\!\big(\sum_k a_k,\, \text{safe}\big)}, \qquad
\mathrm{copart}(a, b) = 1 - \mathrm{deg}(b, a), \qquad
\mathrm{fusion}(C) = \max_{c \in C} c.
$$

On aligned constituent evidence pairs $x = (x^+, x^-)$ and $y = (y^+, y^-)$, relative complement removes $x$ from $y$ when $x^+ \le y^+$ everywhere, and `identity` reports $L_\infty$ agreement on known profiles:

$$
\mathrm{comp}(x, y) = \mathbb{1}\!\big[\forall k,\; x^+_k \le y^+_k\big]\cdot
\Big(\max\!\big(\mathrm{relu}(y^+ - x^+),\,\min(y^+, x^-)\big),\;\;
     \max\!\big(y^-,\,\min(y^+, x^+)\big)\Big),
$$

$$
\mathrm{id}(x, y) = \mathbb{1}[\text{known}(x) \land \text{known}(y)]\cdot
\big(1 - \delta,\; \delta\big),
\qquad
\delta = \min\!\big(1,\; \|x - y\|_\infty\big).
$$

## 3. Sigma ($\Sigma$) and Pi ($\Pi$) Operators

Both $\Sigma$ (disjunctive/additive synthesis of kinds) and $\Pi$ (conjunctive/multiplicative composition of things) share the signed paired-lane operator class `Operator` ([SigmaPiOperator.py](../bin/SigmaPiOperator.py)) and sparse receptive-field host ([SparseGraph.py](../bin/SparseGraph.py)). Axes follow `[destination, source]`.

### Signed paired-lane action and sparse fan-in

Splitting $W = W^+ - W^-$ with $W^+ = \max(W, 0)$ and $W^- = \max(-W, 0)$ routes positive weights lane-to-lane and negative weights across opposite poles, never mixing evidence signs inside a weight:

$$
y^+_i = \sum_j \big(W^+_{ij}\, x^+_j + W^-_{ij}\, x^-_j\big), \qquad
y^-_i = \sum_j \big(W^+_{ij}\, x^-_j + W^-_{ij}\, x^+_j\big).
$$

With `architecture.sparseGraph=true`, each established row gathers only its top-$K$ inputs ($K = 8$, `gather_dot`), while candidate pool rows use dense `paired` evaluation. An optional `filtered_pair` variant gates each pole strictly by its matching weight sign ($W^+ x^+$ and $W^- x^-$).

### Column-simplex normalization and order-boundary partition

Under `architecture.columnNormalizedSigmaPi=true`, `column_simplex` budgets every source column $j$ to unit $L_1$ mass, allocating established rows first and offering only the remaining slack $u_j$ (`op.unknown`) to candidate rows:

$$
\tilde{W}_{\text{est},\,j} = \frac{W_{\text{est},\,j}}{\max\!\big(1,\; \|W_{\text{est},\,j}\|_1\big)}, \qquad
r_j = \max\!\big(0,\; 1 - \|\tilde{W}_{\text{est},\,j}\|_1\big),
$$

$$
\tilde{W}_{\text{cand},\,j} = W_{\text{cand},\,j}\cdot \min\!\left(1,\; \frac{r_j}{\max(\|W_{\text{cand},\,j}\|_1, 10^{-30})}\right), \qquad
u_j = \max\!\big(0,\; r_j - \|\tilde{W}_{\text{cand},\,j}\|_1\big).
$$

At each order boundary, `partition` caps total pole mass per observation without amplifying incomplete observations:

$$
\hat{y} = \frac{y}{\max\!\big(1,\; (1 + 4\varepsilon_{\text{mach}})\sum_{\text{row},\,\text{pole}} y\big)}.
$$

### Log-chart $\Pi$ and mandatory-factor mask

`Pi` computes weighted products in the membership log chart ($\varepsilon_{\log} = 10^{-6}$, `Layers.membership_log`), preserving exact zeroes for absent inputs and mandatory factors ($|W_{ij}| \ge 1$):

$$
\ell_j = \log\mathrm{clip}(x_j, \varepsilon_{\log}, 1), \qquad
z = \mathrm{paired}(W_\Pi, \ell),
$$

$$
\text{present} = \mathrm{paired}\big(\mathrm{sgn}(W_\Pi),\, \mathbb{1}[x > 0]\big), \qquad
\text{hard} = \mathrm{paired}\big(M_{\text{mand}},\, \mathbb{1}[x \le 0]\big), \qquad
y_i = \mathbb{1}[\text{present}_i > 0 \land \text{hard}_i = 0]\cdot e^{z_i},
$$

where $(M_{\text{mand}})_{ij} = \mathrm{sgn}(W_{ij})\,\mathbb{1}[|W_{ij}| \ge 1]$. Gradients of `membership_log` pass for $\varepsilon_{\log} < x \le 1$ and vanish outside.

### Exact inverses and conditional reverse

Every operator carries a thin SVD frame $W \approx U \operatorname{diag}(s) V^\top$ initialized via cyclic Jacobi rotations (`_basis`, 7 sweeps, avoiding host `linalg` fallbacks). Its pseudoinverse $M$ and Greville `row_inverse` (used for support-masked or projected views) invert linear actions, clamping held inputs $H$ by residual subtraction:

$$
M = V \operatorname{diag}(s^+) U^\top, \qquad
s^+_k = \begin{cases} s_k^{-1}, & s_k > \max(2^{-12} s_{\max},\; 2^{-20}), \\ 0, & \text{otherwise,} \end{cases}
\qquad
\hat{x}_{\text{free}} = \mathrm{paired}\!\big(M_{\text{free}},\; y - \mathrm{paired}(W_{\cdot,H}, x_H)\big).
$$

For $\Pi$, `reverse_product` diagonalizes the paired log map in pole sum and difference coordinates, with $|W_\Pi|^+$ the pseudoinverse of $|W_\Pi|$:

$$
\hat{\ell}^+ + \hat{\ell}^- = |W_\Pi|^+(z^+ + z^-), \qquad
\hat{\ell}^+ - \hat{\ell}^- = M_\Pi\,(z^+ - z^-), \qquad
\hat{\ell}^{\pm} = \frac{1}{2}\big((\hat{\ell}^+ + \hat{\ell}^-) \pm (\hat{\ell}^+ - \hat{\ell}^-)\big).
$$

### Local no-backprop frame update

When `training.noBackprop=true` ([LocalLearning.py](../bin/LocalLearning.py)), each stage computes an explicit error target from its frozen weights without an autograd tape, updating its persistent frame $(U, s, V)$ via `advance_frame`:

$$
\Delta U = \Pi^{\text{Sanger}}_U(\Delta W\, V), \qquad
\Delta V = \Pi^{\text{sym}}_V(\Delta W^\top U), \qquad
Q' = \mathrm{NS}^3\!\left(Q + \frac{\Delta Q}{\max(4\|\Delta Q\|_F,\; \|s\|_2)}\right),
$$

$$
\mathrm{NS}(Q) = \frac{1}{2} Q (3 I - Q^\top Q), \qquad
s'_k = \big|s_k + (U'^\top \Delta W\, V')_{kk}\big|,
$$

followed by sign flip on $U'$ columns where $s_k < 0$, and column-simplex clamping $s' \leftarrow s' / \max(1, \|W'\|_1)$ where $\|W'\|_1 = \max_j \sum_i |W'_{ij}|$. Candidate promotion (`promote_frame`) uses disjoint two-row rotations preserving $U^\top U = I$ and existing weights bit-identically.

## 4. Perceptual Towers and Conceptual Ladder

Two extensional perceptual towers feed the conceptual hierarchy ([Spaces.md](Spaces.md), [Orders.md](Orders.md)):

- **`PartSpace` (synthesis, bottom-up from $\mathbf{0}$):** combines ordered atoms (characters, words) gathered by `Codebook.lookup`.
- **`WholeSpace` (analysis, top-down from $\mathbf{1}$):** splits the field via low-frequency binary properties (maximal constant-type runs: letters, capitals, digits, punctuation, whitespace) materialized by `Codebook.materialize_property`.

Both emit located occurrences into the bounded sensory buffer (`SensoryCortex`, `architecture.sensoryCortex = 64` active seats per lane per pump; `attendedPercepts = 256` total table capacity). The first $\Pi$ binds parts and wholes into **basic percepts** (unsigned, extensional, located). Above basic percepts, the same motif repeats across ramified orders:

$$
\underbrace{\text{Parts} \oplus \text{Wholes}}_{\text{extensional, located}}
\;\xrightarrow{\;\Pi_0\;}\; \mathcal{P}_0
\;\xrightarrow{\;\Sigma_0\;}\; \mathcal{C}_0
\;\xrightarrow{\;\Pi_1\;}\; \mathcal{S}_1
\;\xrightarrow{\;\mathrm{Not},\,\Sigma_1\;}\; \mathcal{C}_1
\;\xrightarrow{\;\Pi_2\;}\; \cdots
\;\xrightarrow{\;\mathrm{Not},\,\Sigma_{L-1}\;}\; \mathcal{C}_{L-1}.
$$

| Stratum | Operator | Ontology | Coordinates | Evidence lanes |
| --- | --- | --- | --- | --- |
| Basic percepts $\mathcal{P}_0$ | $\Pi_0$ | Concrete particular | `.where[2]`, `.when` | Positive only $(p, 0)$ |
| Concepts $\mathcal{C}_k$ | $\Sigma_k$ | Signed kind (general) | Opaque $(0, 0)$ | Paired $(e^+, e^-)$ |
| Symbols $\mathcal{S}_k$ | $\Pi_k$ | Intensional thing | Dimensionless | Paired $(e^+, e^-)$ |

Relational and verb arity read prior-tick activations via `DelayedColumns` (`Salience.past`), keeping temporal binding inside the sparse graph. *Rule:* $\Pi$ makes **things** (conjunctions of features); $\Sigma$ makes **kinds** (disjunctions of instances); only `Not` introduces opposition into a higher-order $\Sigma$.

See Appendix A ([orders_ladder.svg](diagrams/orders_ladder.svg)).

## 5. Spaces and Memory Architecture

Canonical per-space coordinate shapes from `bin/architecture.py` (with `whereAxes=3`, so $N_{\text{where}}=24$, $N_{\text{when}}=4$):

| Space | `(nWhere, nWhen)` | Extensional / Intensional | Role |
| --- | :---: | --- | --- |
| `InputSpace` | `(24, 4)` | Extensional | Raw token/pixel stream stamped with registry address and onset |
| `PartSpace` | `(24, 4)` | Extensional | Bottom-up atom/part synthesis tower |
| `ModalSpace` | `(24, 4)` | Extensional | Optional demuxed what/where/when composite |
| `ConceptualSpace` | `(0, 0)` | Intensional (opaque) | Stacked signed $\Sigma$/$\Pi$ conceptual orders $[V, B, 2]$ |
| `WholeSpace` | `(24, 4)` | Extensional | Top-down binary property / region analysis tower |
| `OutputSpace` | `(0, 0)` | Terminal | Scalar/token answer (no positional encoding) |
| `SymbolSpace` | `(24, 4)` | Symbolic / Grammar host | Located symbol occurrences; owns `<compose>`, `<generate>`, `<thought>` |

Persistent and transient cognitive stores surrounding the graph:

- **`STM` (`Memory.STMChunks`):** root array of pending grammatical expression trees.
- **`MTM` (`Memory.MTM` / `BindSymbolLinks`):** temporary links for `bind`, novel `dequeue`/`apply`, and recalled references; reclaimed at zero refs.
- **`LTM` (`LongTermMemory`):** durable ideas (`LTM0`) and relation pairs (`LTM1`); `TruthLayer` provides a flat read view of nonzero-trust claims for luminosity and contradiction checks. Forgetting runs **only** during Sleep.
- **`MotorCortex` & `Proprioception`:** `MotorCortex` accumulates output strokes and emits next-tick feedback `(where, strength)`; `Proprioception` records the previous round's operator, remaining words, clock, and `.where[2]` look/stroke history.

See Appendix B ([vector_spaces.svg](diagrams/vector_spaces.svg)).

## 6. Single-Pump Cognitive Round (Summary)

With `architecture.singlePump=true` and `sparseGraph=true`, each text sentence executes one unmasked opening round (`SensoryCortex.index_input`) followed by focused ticks $t = 1, 2, \dots$. On each tick, the global cognitive state $X_t = (\text{PS}_t, \text{CS}_t, \text{SS}_t, \text{STM}_t, \text{MTM}_t, \text{Motor}_t, \text{Proprio}_t, p_t)$ — where $p_t = (\text{expected}_t, \text{focus}_t, \text{feedback}_t, \dots)$ is `GraphPump.Pump` ([GraphPump.py](../bin/GraphPump.py)) — advances through one matched ascent and descent:

$$
\begin{aligned}
(\mathcal{C}_t, \mathcal{S}_t) &= \mathrm{Ascent}_\text{sparse}\!\big(\mathrm{Select}_{\le 64}(\text{PS}_t, p_{t-1}.\text{expected})\big), \\
a_t &\sim \pi_\theta\!\big(\,\cdot \mid \mathrm{RootView}(\text{STM}_t, \text{Proprio}_t),\; \mathrm{Propose}(\mathcal{C}_t)\,\big), \\
(\text{STM}_t', \text{Motor}_t, \text{PS}_t') &= \mathrm{Apply}(a_t;\; \text{act},\, \text{attach},\, \text{enqueue},\, \text{apply}_{\text{opt}}), \\
p_t &= \mathrm{Descent}\!\big(\mathrm{Attend}_{\text{opt}}(\text{CS}_t, a_t) \;\longrightarrow\; \mathrm{Intent}(\text{SS}_t \to \text{CS}_t \to \text{PS}_t) \;\longrightarrow\; \mathrm{Manifest}\big).
\end{aligned}
$$

All inner ticks stay device-resident (`0/0/0` host reads). At each brick boundary, a single atomic `BreakPacket` executes `LocalLearning.commit()`, optional `PumpPlacement.stage()` ([ConceptPlacement.py](../bin/ConceptPlacement.py)), and `SparseGraph.adopt()`, rejecting the brick if any check is non-finite. `OperatorCritic` ([AttentionNetwork.py](../bin/AttentionNetwork.py)) trains operator choice via local Bellman cost updates logged on `CostTape`. Full operational rules, timing breakdown, and opt-in modes (`activationPlacement`, `parallelWff`, `attentionDownward`, `roundsPerCommit`) are specified in [ModelLoop.md](ModelLoop.md).

See Appendix C ([single_pump_round.svg](diagrams/single_pump_round.svg)).

## Appendix A: Ramified Orders Ladder

![Ramified orders ladder](diagrams/orders_ladder.svg)

## Appendix B: Vector Spaces Pipeline

![Vector spaces pipeline](diagrams/vector_spaces.svg)

## Appendix C: Single-Pump Cognitive Round

![Single-pump cognitive round sequence and timing](diagrams/single_pump_round.svg)
