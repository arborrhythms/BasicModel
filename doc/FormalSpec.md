# BasicModel Formal Specification

**Abstract.** BasicModel represents experience across linked perceptual, conceptual, and symbolic spaces. Its central representation is **Conceptual Space**, a truth space whose signed value in $[-1, 1]$ measures the **luminosity** with which a concept appears to the mind: positive values affirm support, negative values affirm opposition, and values near zero indicate either absence of evidence or unresolved conflict. Every perceptual occurrence carries explicit spatial and temporal coordinates, while concepts generalize into kinds and symbols support compositional grammar and thought.

## 1. Dimensions

Every located representation separates **content** (`.what`) from the three dimensions of human experience: **space** (`.where`), **time** (`.when`), and **possibility** (`.state`).

### `.what` — Percepts, Parts, and Properties

The content of experience is structured by two peer perceptual towers that operate directly on the input field without passing through one another:

- **Part Space (synthesis, bottom-up from zero):** combines ordered elements (characters, words, or local primitives) into composite parts. Each composite carries an ordered witness of its constituents, allowing exact top-down decomposition.
- **Whole Space (PropertySpace; analysis, top-down from one):** partitions the field into regions using a basis of low-frequency **properties** (coarse classes such as letters, capitals, digits, punctuation, and whitespace). A whole is a maximal constant-type run over the field. Properties are allowed to overlap—a capital letter satisfies both *letter* and *capital*—so conjunctions do not mint redundant properties.

Parts and properties are both extensional and carry positive presence only: something is either found to a degree or not found at all.

### `.where`, `.when`, and `.state` — Space, Time, and Possibility

The three experiential dimensions are each encoded as sinusoids in quadrature (sine–cosine pairs scaled into $[0, 1]$):

- **`.where` (space, 24 wires):** a two-place region $[p_{\text{start}}, p_{\text{end}}]$ in three axes $(x, y, z)$, using four quadrature wires per axis per corner ($2 \times 3 \times 4 = 24$).
- **`.when` (time, 4 wires):** a single onset clock $s$ marking when an occurrence begins.
- **`.state` (possibility, 2 wires):** a discrete modal ordinate $\theta \in [0, 1]$ distinguishing actual from alternative or hypothetical states.

## 2. Muxed Percepts and Common Sense

Each coordinate wire is carried on two evidence lanes `(for, against)`. Concatenating content with the coordinate bands yields a single muxed percept vector:

$$
\mathbf{z} = \Big[\,
\mathbf{x}_{\text{what}} \;\Big\Vert\;
\mathbf{r}_{\text{where}}^{\pm} \;\Big\Vert\;
\mathbf{t}_{\text{when}}^{\pm}
\;\Big(\Big\Vert\; \mathbf{s}_{\text{state}}^{\pm}\Big)
\,\Big].
$$

With three spatial axes, the positional band adds $2 \times (24 + 4) = 56$ values (or $60$ when modal `.state` is attached). This shared multiplexing acts as the model's **common sense**: distinct features and properties from separate modalities are unified whenever they occupy the same region and onset.

## 3. Modalities

The model interacts with its environment and internal state through **three input modalities** and **two output modalities**:

### Inputs

- **Words:** discrete lexical streams (tokens, characters, and grammatical delimiters) mapped into parts and run-based properties.
- **Intensity:** continuous sensory magnitudes and spatial fields (such as visual brightness or numeric quantities) represented directly as graded activation levels.
- **Proprioception:** an internal **input** modality—not a memory space—reporting the model's immediate bodily and task state from the previous round: the last chosen operator, motor cursor position, remaining word budget and pending unit status. What attention lit, and its `.where`, stand on the graph's nodes and not here.

### Outputs

- **Motor / Words:** discrete strokes emitted through Motor Cortex and decoded back into text or word sequences through the shared order-0 inverse.
- **Intensity / Continuous:** graded magnitudes and spatial or numeric readouts emitted directly from the conceptual field without a discrete grammar walk.

## 4. Truth and Mereology

Conceptual propositions carry paired unsigned evidence poles $e = (e^+, e^-) \in [0, 1]^2$, representing support *for* and *against*. Their net signed value is $v = e^+ - e^- \in [-1, 1]$, the luminosity of the proposition in Conceptual Space.

| Value | $(e^+, e^-)$ | Signed $v$ | `Not` $(e^-, e^+)$ | `Non` $(1 - \|v\|)$ | Meaning |
| --- | :---: | :---: | :---: | :---: | --- |
| **T** | $(1, 0)$ | $+1$ | $(0, 1)$ | $0$ | Supported, unopposed |
| **F** | $(0, 1)$ | $-1$ | $(1, 0)$ | $0$ | Opposed, unsupported |
| **B** | $(1, 1)$ | $0$ | $(1, 1)$ | $1$ | Conflicting evidence |
| **U** | $(0, 0)$ | $0$ | $(0, 0)$ | $1$ | No evidence |

Affirming negation (**`Not`**) exchanges the two poles (negating $v$). Non-affirming negation (**`Non`**) measures the undecided residual, completing the partition of unity $t + f + \mathrm{non} = 1$.

### Mereology

On aligned feature vectors $a, b \in [0, 1]^d$, parthood is coordinatewise containment and graded overlap measures directed shared mass:

$$
a \sqsubseteq b \iff \forall k,\; a_k \le b_k,
\qquad
\mathrm{deg}(a, b) = \frac{\sum_k \min(a_k, b_k)}{\sum_k a_k}.
$$

Fusion joins codes by elementwise maximum; relative complement removes one aligned profile from another while respecting containment; identity compares two known profiles by their largest coordinate gap.

## 5. Sigma and Pi

All higher-order mappings are built from two dual operators over paired evidence lanes `(for, against)`. Each signed weight splits into nonnegative parts $W = W^+ - W^-$ with $W^+ = \max(W, 0)$ and $W^- = \max(-W, 0)$: positive edges preserve polarity while negative edges swap lanes.

### $\Sigma$ (disjunctive synthesis of kinds)

$$
y_i^+ = \sum_{j} \big(W^+_{ij} x^+_j + W^-_{ij} x^-_j\big),
\qquad
y_i^- = \sum_{j} \big(W^+_{ij} x^-_j + W^-_{ij} x^+_j\big).
$$

$\Sigma$ gathers alternative instances into a general kind, staying active when any supporting input is present.

### $\Pi$ (conjunctive composition of things)

$$
y_i = \prod_{j} x_j^{W_{ij}},
\qquad
\log y_i = \sum_{j} W_{ij} \log x_j.
$$

$\Pi$ multiplies constituent factors in the log chart (with a safe positive floor). A **factor mask** enforces exact zeros whenever a required factor ($|W_{ij}| \ge 1$) is absent or no connected positive source is present, preventing missing constituents from leaking activation into a conjunction.

## 6. Normalization and Regularization

Outgoing weights from each source $j$ share a unit $L_1$ budget. Established units are normalized first; candidate units may claim only the remaining slack $u_j$. At each order boundary, a **reversible dividing neuron** normalizes activations across all competing units and poles using an incoming bias $b_{\text{in}}$ (initialized to $1$ and inheriting the preceding layer's activation-weighted unexplained outgoing mass $b_{\text{next}} = g + \sum_j a_j u_j$):

$$
\sum_{i \in \text{est}} |W_{ij}| + \sum_{i \in \text{cand}} |W_{ij}| + u_j = 1 \;\; (u_j \ge 0),
\qquad
d = b_{\text{in}} + \sum_i y_i,
\qquad
\hat{y}_i = \frac{y_i}{d},
\qquad
g = \frac{1}{d}.
$$

Because $g$ preserves the denominator degree of freedom, the downward traversal reverses normalization exactly via $y_i = \hat{y}_i / g$. Three structural regularizers keep the graph sparse and stable: each established unit reads at most $K = 8$ established inputs, small candidate coefficients outside the strongest group are soft-thresholded toward zero at commit boundaries, and remaining capacity represents explicit *unknown* slack rather than an extra vote.

## 7. SVD Weights

Each linear operator maintains a thin singular-value frame and its pseudoinverse:

$$
W = U \operatorname{diag}(s) V^\top,
\qquad
W^+ = V \operatorname{diag}(s^+) U^\top,
$$

where singular values below a relative cutoff are zeroed in $s^+$. This gives exact conditional reversal: held inputs are projected forward and subtracted as a residual before inverting onto the free variables. Under local learning (without backpropagation), each layer updates its persistent frame $(U, s, V)$ from explicit local error targets using bounded tangent rotations and orthogonal retraction, followed by outgoing simplex clamping. New candidate units are admitted via rank-preserving rotations that leave existing weights unchanged.

## 8. Q Learning

Operator choice across the shared grammar and thought menu is trained with local one-step Bellman expected-cost updates rather than global backpropagation:

$$
Q(s_t, a_t) \leftarrow c_t + \gamma \min_{a'} Q(s_{t+1}, a'),
$$

where $s_t$ summarizes the active roots, proprioception, and phase, $a_t$ is the selected operator, $c_t$ is the immediate transition cost, and $\gamma$ discounts future cost. Terminal reconstruction and answer errors anchor the cost tape at sentence end; local inverse credit flows back from the critic to attention's emitted percepts, temporal bindings, and delayed recall.

## 9. Cognition and Imagination

Both emit located occurrences into the bounded attended sensory buffer (up to 64 active seats per lane per round). The first $\Pi$ binds parts and properties into **basic percepts**, and higher-order **symbols** are themselves percepts (intensional things formed by $\Pi_k$):

$$
\mathcal{P}_0 \;\xrightarrow{\;\Sigma_0\;}\; \mathcal{C}_0
\;\xrightarrow{\;\Pi_1\;}\; \mathcal{S}_1
\;\xrightarrow{\;\text{Not},\,\Sigma_1\;}\; \mathcal{C}_1
\;\xrightarrow{\;\Pi_2\;}\; \cdots
\;\xrightarrow{\;\text{Not},\,\Sigma_{L-1}\;}\; \mathcal{C}_{L-1}.
$$

| Stratum | Operator | Role | Coordinates | Evidence |
| --- | --- | --- | --- | --- |
| **Percepts** — Basic percepts $\mathcal{P}_0$ | $\Pi_0$ | Concrete occurrence | `.where`, `.when` | Positive only $(p, 0)$ |
|   ↳ Symbols $\mathcal{S}_k$ | $\Pi_k$ | Higher-order percept (intensional thing) | Dimensionless | Paired $(e^+, e^-)$ |
| **Concepts** $\mathcal{C}_k$ | $\Sigma_k$ | General kind | Opaque (none) | Paired $(e^+, e^-)$ |

Delayed edges supply prior-tick activations inside the same graph to capture relational and verbal arity. **Imagination** runs top-down: descending from symbolic or conceptual intent through the inverse $\Sigma$ and $\Pi$ maps projects expected or requested percepts into perceptual space, guiding the next look without overwriting observed sensory receipts.

### Dependent Co-Origination, Attachment ($\alpha$), and World/Mental Errors

Where bottom-up input $I \in [0, 1]$ meets top-down attention $O \in [0, 1]$ on each evidence lane `(for, against)`, experience luminosity is governed by the normalized rational blend:

$$
z(I, O) = \frac{b\, I + O I + \alpha\, O}{b + 1 + \alpha} \in [0, 1],
$$

where $b \ge 0$ is the will/salience of the **world**, $O I$ is the interaction term capturing the **dependent co-origination** of perception and attention, and $\alpha \ge 0$ is the **attachment / will of the organism**.

- **Zero attachment ($\alpha = 0$, default waking knowing mind):** $z = I \cdot \frac{b + O}{b + 1}$. Absent input yields $z = 0$ identically (strict zero hallucination), the interaction term still rewards co-arising agreement, and wide-open expectation $O = (1, 1)$ is an exact unmasked identity ($z = I$).
- **Active attachment / will / imagination ($\alpha > 0$):** smoothly introduces autonomous top-down presence $\frac{\alpha}{b + 1 + \alpha} O$ (approaching pure imagination $z \to O$ as $b = 0, \alpha \to \infty$).

Measured against $z$, the subtractive differences partition into mirror-symmetric **Mental Error** (trains $\Sigma/\Pi$) and **World Error** (drives motor action and gaze), invariant under $(I, b) \leftrightarrow (O, \alpha)$:

$$
e_{\text{mental}} = z - O = \frac{b(I - O) + O(I - 1)}{b + 1 + \alpha},
\qquad
e_{\text{world}} = z - I = \frac{\alpha(O - I) + I(O - 1)}{b + 1 + \alpha}.
$$

At wide-open awareness ($\alpha = 0,\ O = (1, 1)$), **World Error** vanishes identically ($e_{\text{world}} = 0$). At $\alpha = 0,\ I = 0,\ O = 1$, luminosity stays strictly zero ($z = 0$, zero hallucination) while **Mental Error** is $-1$ (signaling the missing expectation). In short: $z$ governs **appearance** (luminosity), while **World Error** and **Mental Error** govern **change** (action and learning).

See Appendix A ([orders_ladder.svg](diagrams/orders_ladder.svg)).

## 10. Spaces and Memory

| Space | Coordinates | Nature | Role |
| --- | :---: | --- | --- |
| Input Space | `.where`, `.when` | Extensional | Raw sensory stream stamped with place and onset |
| Part Space | `.where`, `.when` | Extensional | Bottom-up synthesis of ordered parts |
| Whole Space (PropertySpace) | `.where`, `.when` | Extensional | Top-down analysis by primitive properties |
| Conceptual Space | None (opaque) | Truth space | Stacked signed orders $[-1, 1]$ measuring luminosity |
| Symbol Space | `.where`, `.when` | Symbolic host | Zero-dim references and grammar operations |
| Output Space | None (terminal) | Terminal | Emitted answer or action target |

Sensory, memory, and motor strata surrounding the graph:

- **Sensory Cortex:** bounded attended sensory buffer (up to 64 active perceptual seats per lane per round) at the order-0 boundary, where incoming percepts meet top-down expectations without overwriting observed sensory receipts.
- **Short-Term Memory (STM):** isolated apex working-root array of pending expression trees with in-degree 0 from bottom-up ascent and no automatic mid-sentence descent (bridging into the main graph only on `close`/`publish` or explicit `visualize`/`imagine`).
- **Medium-Term Memory (MTM):** temporary links for bound references and recalled concepts, reclaimed when unreferenced.
- **Long-Term Memory (LTM):** durable episodic ideas and relation pairs; a flat truth view exposes nonzero-trust claims for consistency checks. Forgetting runs **only** during Sleep.
- **Motor Cortex:** accumulates output strokes and feeds `(where, strength)` back on the next ascent.

See Appendix B ([vector_spaces.svg](diagrams/vector_spaces.svg)).

## 11. Cognitive Round Summary

Each sentence begins with one unmasked opening look, then advances through matched ascent-and-descent ticks on a single sparse graph:

| Stage | Spaces | Operation |
| --- | --- | --- |
| Opening Look | Input → Part / Whole → CS | Evaluate full input unmasked; index occurrences and opening field (no forgetting). |
| 1. Ascent | PS → CS → SS | Select up to 64 occurrences gated by expectation; evaluate $\Pi$/$\Sigma$ ladder upward. |
| 2. Attention & Proposal | CS, Proprioception → Q-Critic | Pick peak concept, propose leaf, read roots + proprioception, sample operator. |
| 3. Action & Edits | SS, STM, Motor, PS | Emit motor stroke, apply grammar rule or swap to STM, accept enqueued leaf. |
| 4. Top-Down Emphasis | Attention → CS *(opt-in)* | Add top-down emphasis onto live seats before descent (explicit roots take priority). |
| 5. Single Descent | SS → CS → PS | Propagate intent downward; emit next-tick expectation, focus, and order-0 receipt. |
| 6. Rollover & Register | All active lanes | Reset closed lanes, seal completed motor output, carry state to tick $t+1$. |
| Brick-End Commit | Local Learner → Graph | Update local frames and apply atomic commit check; reject batch if invalid. |
| Sleep | LTM, CS | Replay, promote durable concepts, consolidate weights, and perform forgetting. |

In the opt-in two-way pipelined lattice filter, after the unmasked opening look, each subsequent round overlaps `Ascent(t)` with `Descent(t-1)` and carries prior-round **World Error** and **Mental Error** propagation alongside the forward streams (with zero intra-brick weight staleness).

See Appendix C ([single_pump_round.svg](diagrams/single_pump_round.svg)).

## Appendix A: Ramified Orders Ladder

![Ramified orders ladder](diagrams/orders_ladder.svg)

## Appendix B: Vector Spaces Pipeline

![Vector spaces pipeline](diagrams/vector_spaces.svg)

## Appendix C: Single-Pump Cognitive Round

![Single-pump cognitive round sequence and timing](diagrams/single_pump_round.svg)
