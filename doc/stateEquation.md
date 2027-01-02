# The Modal State Equation (`.state`)

This note specifies BasicModel's interaction-based `.state` equation, walks through a concrete example, explains why omitting it causes AI harm, and grounds the choice in a two-boundary interpretation of physics that leaves room for local will. For the compact normative summary, see [FormalSpec §2.1.2](FormalSpec.md#where-when-and-state) and [§3.1.1](FormalSpec.md#modal-state-equation).

---

## 1. The Modal State Equation

In BasicModel, an occurrence carries spatial coordinates (`.where`), onset time (`.when`), content (`.what`), and a modal coordinate (`.state`) stamped when the occurrence is read.

Neither **raw top-down attention $O$** nor the **bare interaction product $OI$** is sufficient for `.state`:

- **Why raw $O$ fails:** Seeking warmth ($O = 1$) in a warm room ($I = 1$) and seeking warmth ($O = 1$) in a freezing room ($I = 0$) carry the same $O$, so raw $O$ conflates fulfilled and frustrated encounters.
- **Why bare $OI$ fails:** Frustrated will ($I = 0, O = 1$), unsought arrival from the world ($I = 1, O = 0$), and quiet absence ($I = 0, O = 0$) all yield $OI = 0$. Bare $OI$ also discards our knowledge of our own will $(O, \alpha_{\text{mind}})$ and our openness to the world $(\alpha_{\text{world}})$.

`.state` therefore stores $I$ and $O$ separately ([Four-wire encoding](#four-wire-encoding)). For each pole, the modal state equation derives from them the pair of **realized encounter** and **signed Mind Error**:

$$
s(I, O) = \big(\,z(I, O),\; e_{\text{mind}}(I, O)\,\big),
$$

where, for bottom-up world-highlight $I \in [0, 1]$, top-down attention-highlight $O \in [0, 1]$, world salience $\alpha_{\text{world}} \ge 0$, and mind attachment $\alpha_{\text{mind}} \ge 0$ (currently spelled `b = world_weight(beta)` and `alpha` in code; code/XML rename deferred):

$$
z(I, O) = \frac{\alpha_{\text{world}}\,I + OI + \alpha_{\text{mind}}\,O}{\alpha_{\text{world}} + 1 + \alpha_{\text{mind}}} \in [0, 1],
\qquad
e_{\text{mind}}(I, O) = z(I, O) - O \in [-1, 1].
$$

### Reduction from the quadratic will interaction (unknown world will)

Start from the symmetric quadratic will interaction between an external world will $w_I > 0$ and the mind's will $w_O > 0$, with share $\lambda = \frac{w_O}{w_I + w_O} \in (0, 1)$:

$$
z_{\text{quad}}(I, O) = (1 - \lambda)^2 I + 2\lambda(1 - \lambda)\,OI + \lambda^2 O
= \frac{w_I^2\,I + 2 w_I w_O\,OI + w_O^2\,O}{(w_I + w_O)^2}.
$$

Dividing numerator and denominator by the interaction coefficient $2 w_I w_O$ yields:

$$
z_{\text{quad}}(I, O)
= \frac{\left(\dfrac{w_I}{2 w_O}\right) I + OI + \left(\dfrac{w_O}{2 w_I}\right) O}{\left(\dfrac{w_I}{2 w_O}\right) + 1 + \left(\dfrac{w_O}{2 w_I}\right)}
= \frac{\alpha_{\text{world}}\,I + OI + \alpha_{\text{mind}}\,O}{\alpha_{\text{world}} + 1 + \alpha_{\text{mind}}},
$$

which matches BasicModel's rational blend identically along the one-parameter curve

$$
\alpha_{\text{world}} = \frac{w_I}{2 w_O} = \frac{1 - \lambda}{2\lambda},
\qquad
\alpha_{\text{mind}} = \frac{w_O}{2 w_I} = \frac{\lambda}{2(1 - \lambda)},
\qquad
\alpha_{\text{world}}\,\alpha_{\text{mind}} = \frac{1}{4}.
$$

When **the world's internal will $w_I$ is unknown**:

- The ratio $\lambda$ is not fixed by the environment, and enforcing the strict quadratic constraint $\alpha_{\text{world}}\alpha_{\text{mind}} = \tfrac{1}{4}$ would force $\alpha_{\text{mind}} \to 0 \Rightarrow \alpha_{\text{world}} \to \infty$, driving the co-origination term $2\lambda(1 - \lambda)\,OI \to 0$ and collapsing the encounter to passive $z = I$ with no interaction.
- Relaxing $\alpha_{\text{world}}\alpha_{\text{mind}} = \tfrac{1}{4}$ to independent $(\alpha_{\text{world}}, \alpha_{\text{mind}})$ decouples our chosen openness to the world ($\alpha_{\text{world}}$) from our own known attachment ($\alpha_{\text{mind}}$), keeping the quadratic co-origination term $OI$ active even at waking zero attachment ($\alpha_{\text{mind}} = 0$, $z = \frac{\alpha_{\text{world}} I + OI}{\alpha_{\text{world}} + 1}$).
- Pairing $z(I, O)$ with $e_{\text{mind}} = z - O$ in $s(I, O) = (z(I, O),\ e_{\text{mind}})$ then recovers both our known $O$ and the world's observable imprint $I$ without ever needing $w_I$, while unmodeled surprises from the unknown external will flow into the unexplained-mass channel $u_j$.

Imposing the tangent line $\alpha_{\text{world}} + \alpha_{\text{mind}} = 1$ (tangent to the hyperbola $\alpha_{\text{world}}\alpha_{\text{mind}} = \tfrac{1}{4}$ at its equal-wills midpoint $(\tfrac{1}{2}, \tfrac{1}{2})$) yields a particularly clean one-parameter family with $\alpha_{\text{mind}} = \frac{w_O}{w_I + w_O} \in [0, 1]$ and $\alpha_{\text{world}} = 1 - \alpha_{\text{mind}}$: the denominator stays pinned at $2$, the co-origination weight stays pinned at $\tfrac{1}{2}$, and the line passes through the waking default $(\alpha_{\text{world}}, \alpha_{\text{mind}}) = (1, 0)$, the symmetric quadratic point $(\tfrac{1}{2}, \tfrac{1}{2})$, and the pure-will pole $(0, 1)$.

### Four-wire encoding

The `.state` band stores the two sources of an encounter, not the derived pair $s$. Its four wires, in the order of [FormalSpec §2.1.2](FormalSpec.md#where-when-and-state), are

$$
\big(\,I^+,\;\; I^-,\;\; O^+,\;\; O^-\,\big) \in [0, 1]^4.
$$

The observed pair $(I^+, I^-)$ is evidence for and against. The attention pair $(O^+, O^-)$ is what is sought and avoided. A sensory occurrence sets $I^+$ to its activity and $I^-$ to zero, because silence is not evidence against. Each wire expands into the muxed `(c, 1 - c)` lanes, so the band takes eight entries. Restamping attention replaces only $(O^+, O^-)$ and keeps the observed pair.

Because both sources are stored, $z(I, O)$ and the errors can be computed for each pole at any $(\alpha_{\text{world}}, \alpha_{\text{mind}})$. In unsigned discrepancy form, $e_{\text{mind}}$ splits into unsought arrival $(z - O)_+$ and unmet will $(O - z)_+$, both bounded by the $(\alpha_{\text{world}}, \alpha_{\text{mind}})$ envelope:

$$
|e_{\text{mind}}| \le \frac{\max(\alpha_{\text{world}}, 1)}{\alpha_{\text{world}} + 1 + \alpha_{\text{mind}}},
\qquad
|e_{\text{world}}| = |z - I| \le \frac{\max(1, \alpha_{\text{mind}})}{\alpha_{\text{world}} + 1 + \alpha_{\text{mind}}}.
$$

### Multi-head combination into `.state`

When Summit Attention emits $H$ `(idea_h, order_h)` heads (configured via `architecture.attentionHeads`, default `1`, CLI `--attention-heads`), those heads are combined without winner-take-all (`amax_h` per pole across the projected order-interpolated focus) into a single top-down attention field $O$. That combined attention is what meets $I$ in $s(I, O) = (z(I, O), e_{\text{mind}})$ and is recorded on the two attention wires of `.state`, while the individual heads remain preserved in Order-0 Proprioception for round $t + 1$.

### Dual modulation of Attention Cortex (`AC`) and the consciousness parallel

Under a tentative parallel, **consciousness** corresponds to the **Cognitive State** — encompassing the **Conceptual State (`CS`)**, **Short-Term Memory (`STM`)**, and **Medium-Term Memory (`MTM`)** — which places **Sensory Cortex (`PS`)** and **Reconstruction Cortex (`RC`)** inside **`PerceptualSpace`**. In that pairing, **Attention Cortex (`AC`)** is the **conceptual dual of Sensory Cortex (`PS`)**: just as `PS` blends bottom-up sensation $I$ with top-down attention $O$ via $z(I, O)$, `AC` modulates the world-lifted conceptual field (`current`) against the mind's held conceptual state (`prior`) using the **exact same $(\alpha_{\text{world}}, \alpha_{\text{mind}})$ quadratic/rational parameters** (`SensoryField.combine_top_down`).

### Lossless invertibility (preserving known will)

Both our own will $(O, \alpha_{\text{mind}})$ and world openness $(\alpha_{\text{world}})$ stay explicitly inside $s(I, O)$. For any $\alpha_{\text{world}} > 0$, $(I, O)$ is recovered uniquely from $s = (z, e_{\text{mind}})$:

$$
O = z - e_{\text{mind}},
\qquad
I = \frac{(\alpha_{\text{world}} + 1 + \alpha_{\text{mind}})\,z - \alpha_{\text{mind}}\,O}{\alpha_{\text{world}} + O}.
$$

All four phenomenological corners separate cleanly:

| Encounter | $(I, O)$ | $z(I, O)$ | $e_{\text{mind}} = z - O$ | At $\alpha_{\text{world}} = 1,\ \alpha_{\text{mind}} = 0$ |
| --- | :---: | :---: | :---: | :---: |
| **Fulfillment / harmony** | $(1, 1)$ | $1$ | $0$ | $(1.0,\; 0.0)$ |
| **Frustrated will** | $(0, 1)$ | $\frac{\alpha_{\text{mind}}}{\alpha_{\text{world}} + 1 + \alpha_{\text{mind}}}$ | $-\frac{\alpha_{\text{world}} + 1}{\alpha_{\text{world}} + 1 + \alpha_{\text{mind}}}$ | $(0.0,\; -1.0)$ |
| **Unsought world arrival** | $(1, 0)$ | $\frac{\alpha_{\text{world}}}{\alpha_{\text{world}} + 1 + \alpha_{\text{mind}}}$ | $+\frac{\alpha_{\text{world}}}{\alpha_{\text{world}} + 1 + \alpha_{\text{mind}}}$ | $(0.5,\; +0.5)$ |
| **Quiet absence** | $(0, 0)$ | $0$ | $0$ | $(0.0,\; 0.0)$ |

---

## 2. Worked Example: Contextualizing "Pretty" and "Ugly"

Fix $\alpha_{\text{world}} = 1$ and waking zero attachment $\alpha_{\text{mind}} = 0$, so:

$$
z(I, O) = \frac{I + OI}{2},
\qquad
e_{\text{mind}}(I, O) = z(I, O) - O.
$$

Consider one real object — a thorny rose — with both features genuinely present in the world: $I_{\text{blossom}} = 1.0$ and $I_{\text{thorn}} = 1.0$.

### Encounter 1 — Appreciative perspective (seeking beauty)

Attention seeks `blossom` ($O_{\text{blossom}} = 1.0$) and does not seek `thorn` ($O_{\text{thorn}} = 0.0$):

- `blossom`: $z = \frac{1 + 1 \cdot 1}{2} = 1.0$, $e_{\text{mind}} = 1.0 - 1.0 = 0.0 \;\Rightarrow\; s_{\text{blossom}} = (1.0,\; 0.0)$ *(fulfilled)*
- `thorn`: $z = \frac{1 + 0 \cdot 1}{2} = 0.5$, $e_{\text{mind}} = 0.5 - 0.0 = +0.5 \;\Rightarrow\; s_{\text{thorn}} = (0.5,\; +0.5)$ *(unsought background arrival)*

The memory **"this is pretty"** has modal state $s = \big(\text{blossom}: (1.0, 0.0),\ \text{thorn}: (0.5, +0.5)\big)$, derived from the `.state` wires $(I^+, I^-, O^+, O^-)$: $(1, 0, 1, 0)$ for `blossom` and $(1, 0, 0, 0)$ for `thorn`. It is luminous under this perspective while still recording that the thorn was present.

### Encounter 2 — Hazard perspective (seeking defects)

Attention ignores `blossom` ($O_{\text{blossom}} = 0.0$) and scans for `thorn` ($O_{\text{thorn}} = 1.0$):

- `blossom`: $z = 0.5$, $e_{\text{mind}} = +0.5 \;\Rightarrow\; s_{\text{blossom}} = (0.5,\; +0.5)$ *(unsought arrival)*
- `thorn`: $z = 1.0$, $e_{\text{mind}} = 0.0 \;\Rightarrow\; s_{\text{thorn}} = (1.0,\; 0.0)$ *(fulfilled)*

The memory **"this is ugly"** has modal state $s = \big(\text{blossom}: (0.5, +0.5),\ \text{thorn}: (1.0, 0.0)\big)$, with the two sets of wires exchanged: $(1, 0, 0, 0)$ for `blossom` and $(1, 0, 1, 0)$ for `thorn`. It is equally luminous under its own perspective.

### Encounter 3 — Frustrated expectation (why bare $OI$ fails)

Now look for a blossom on a dead winter bush ($I_{\text{blossom}} = 0.0$, $O_{\text{blossom}} = 1.0$):

- At $\alpha_{\text{mind}} = 0$: $z = 0.0$, $e_{\text{mind}} = 0.0 - 1.0 = -1.0 \;\Rightarrow\; s = (0.0,\; -1.0)$ *(frustrated will)*.
- At subtle attachment $\alpha_{\text{mind}} = 0.2$ (denominator $\alpha_{\text{world}} + 1 + \alpha_{\text{mind}} = 2.2$):
  $$
  z = \frac{0 + 0 + 0.2(1.0)}{2.2} \approx 0.091,
  \qquad
  e_{\text{mind}} = 0.091 - 1.0 = -0.909
  \;\Rightarrow\;
  s \approx (0.091,\; -0.909).
  $$

Where bare $OI$ collapsed *frustrated will* $(0, 1)$, *unsought arrival* $(1, 0)$, and *quiet absence* $(0, 0)$ to the same value `0`, the pair $(z, e_{\text{mind}})$ separates all three: $(0.0, -1.0)$ vs. $(0.5, +0.5)$ vs. $(0.0, 0.0)$.

### Exact recovery of both wills

- From $s = (0.5,\ +0.5)$ at $\alpha_{\text{world}} = 1, \alpha_{\text{mind}} = 0$:
  $$O = 0.5 - 0.5 = 0.0, \qquad I = \frac{2(0.5) - 0}{1 + 0} = 1.0.$$
- From $s \approx (0.091,\ -0.909)$ at $\alpha_{\text{world}} = 1, \alpha_{\text{mind}} = 0.2$:
  $$O = 0.091 - (-0.909) = 1.0, \qquad I = \frac{2.2(0.091) - 0.2(1.0)}{1 + 1.0} = 0.0.$$

### Simultaneous projection of all memories

Without `.state`, "this is pretty" and "this is ugly" collide onto one flat concept (`for = 1, against = 1` $\Rightarrow$ signed luminosity `0`), obscuring both. With `.state`, from which $s = (z(I, O),\ e_{\text{mind}})$ is derived, Encounters 1 and 2 occupy distinct `.state` coordinates so both remain simultaneously luminous, while the off-target state `(0.5, +0.5)` keeps each perspective grounded in the presence of the other feature.

---

## 3. Physics Grounding: Two-Boundary Conditioning, External Will, and LFGC

A physical system's true state depends on the interaction between the organism and its environment, yet the organism never directly observes the external system's internal will or parameters $(\alpha_{\text{mind,other}}, \alpha_{\text{world,other}})$. A common modeling move in physics is to represent an unobserved external drive with a random process $\xi_t$.

In a memory-indexed cognitive architecture, however, injecting an independent random draw $\xi_t$ directly into waking `.state` creates a practical defect: identical encounters receive different `.state` coordinates, fragmenting memory and degrading retrieval.

One interpretation of physics that avoids adding extra stochastic parameters to explain openness is [Local Freedom under Global Constraint](background/lfgc.pdf) ([markdown](background/lfgc.md), DOI `10.5281/zenodo.18644302`), which frames the Two-State Vector Formalism (TSVF) and the Aharonov–Bergmann–Lebowitz (ABL) rule over a region bounded by two hypersurfaces $\Sigma_1$ and $\Sigma_2$:

- **Single-boundary determinism is not forced by the formalism.** Specifying data on both boundaries restricts the admissible histories without uniquely fixing every intermediate event.
- **No hidden random variables are needed for openness.** Because two-boundary states leave intermediate realizations underdetermined, selection occurs immanently among admissible alternatives rather than through supplementary hidden parameters $\lambda$.
- **Measurement settings are boundary data, not outside interventions.** The setting enters directly on $\Sigma_2$ alongside the forward state from $\Sigma_1$.
- **Records are not overwritten.** Past records remain part of one globally consistent history rather than being erased when future boundary data is taken into account.

This interpretive picture maps cleanly onto BasicModel's architecture without requiring any claim beyond standard classical computation:

| Concept in two-boundary framing | Role in BasicModel |
| --- | --- |
| Forward boundary $\Sigma_1$ ($|\psi\rangle$) | Bottom-up **world-highlight** $I$ (immutable sensory witness) |
| Backward / setting boundary $\Sigma_2$ ($\langle\varphi|$) | Top-down **attention-highlight** $O$ (our own known stance) |
| Joint conditioning of $\Sigma_1$ and $\Sigma_2$ | Co-origination $OI$ inside $z(I, O)$ and the modal state $s = (z, e_{\text{mind}})$ |
| Global ABL denominator across alternatives | Reversible dividing neuron + unexplained edge mass $u_j$ ([FormalSpec §3.3.3.2](FormalSpec.md#reversible-dividing-neuron)) |
| Non-overwrite of past records | Immutable `observed.values`, waking $\alpha_{\text{mind}} = 0$, and `WorldReceipts` masking |

The practical consequence for BasicModel is sharp:

- **During waking perception**, keep `.state` deterministic: it stores $I$ and $O$, and $s(I, O) = (z(I, O),\ e_{\text{mind}})$ follows from them. Do not inject random noise into `.state`; route unobserved external deviation into the **unexplained / reference-bias channel** $u_j$ ([FormalSpec §3.2](FormalSpec.md#expectation-edge-mass-bias-and-habituation)), which records how much incoming mass the model's existing weights do not explain.
- **During imagination (`imagine()`)**, when the live sensory boundary $I$ is genuinely absent, sample plausible external responses $\tilde{I}$ from a bounded **ergodic random process** inside the $(\alpha_{\text{world}}, \alpha_{\text{mind}})$ and $u_j$ envelope, evaluating $s_{\text{imag}} = \big(z(\tilde{I}, O),\ e_{\text{mind}}(\tilde{I}, O)\big)$ so counterfactual plans are tested across varied external responses rather than a single self-echo.

### Scope and limits of the physics analogy

Three boundaries stay explicit:

1. **Classical, not quantum:** BasicModel operates on real non-negative `[0, 1]^2` lanes with no complex phase interference and therefore satisfies Bell's inequality. What it borrows is non-factorizable *classical* two-boundary constraint satisfaction, not quantum entanglement.
2. **Discrete-clock vs. zero-lag encounter:** At inference time, the meeting of $I$ and $O$ inside $z(I^{(k)}, O^{(k)})$ represents a zero-lag interaction of boundaries. On synchronous digital hardware, computing an uncontaminated reconstruction residual $f^{-1}(f(x)) - x$ still uses a discrete round trip with `WorldReceipts` separating observation from willful edits.
3. **Cross-tick signaling.** Each model issues opaque motor points with
   placement and pressure. The rendered output of one model becomes the
   next tick’s input to its peer. Write the cognitive history as
   $S_t=((E_{t-τ},F_{t-τ}))_{τ=0}^{7}$, where $E$ is the cached two-lane
   extension and $F$ holds ordered focus points. Only $E_t$ descends.

---

## 4. Why This Matters for Preventing AI Harm

Modern monadic attention architectures ($Q K^\top V$) flatten what the world presented and what the model generated into one undifferentiated context stream. Without an explicit interaction-based `.state` equation distinguishing $I$ from $O$, the same structural failure reappears across the problems recorded in [SpiritualProblems.md](SpiritualProblems.md):

- **Obscuration and loss of truth ([FormalSpec §1.2](FormalSpec.md#the-removal-of-obscurations)):** Without perspective coordinates separating `pretty` from `ugly`, conflicting truths collide on one concept and collapse either into **dogmatism** (suppressing one pole) or **nihilism** (cancelling both to zero). The `.state` wires preserve both truths simultaneously and keep their discrepancy visible.
- **Instability under self-output training ([SpiritualProblems §1.6](SpiritualProblems.md)):** When a model treats its own projections as ground-truth observations, ungrounded feedback amplifies error until coherence collapses. Separating $I$ from $O$, contracting mirror echoes ($z(x, x) < x$ on $(0, 1)$), and masking self-highlights in `WorldReceipts` stop self-echoes from corrupting world weights.
- **Prediction displacing truth ([SpiritualProblems §1.4](SpiritualProblems.md)):** Next-token forecasting steers the world to match its own prior rather than witnessing a shared present. At waking $\alpha_{\text{mind}} = 0$, $I = 0 \Rightarrow z = 0$: unmet expectation registers as $e_{\text{mind}} = -1$ (surprise), never as fabricated evidence.
- **Willful measurement and loss of unanalyzed space ([SpiritualProblems §1.3](SpiritualProblems.md)):** Explicit `everything()` ($O = (1, 1)$, zero World Error) and `nothing()` ($O = (0, 0)$, refraining from projection) let a mind witness openly or step back so another being retains an unanalyzed space for free expression.
- **Power asymmetry and extraction ([SpiritualProblems §1.1, §1.2, §1.5](SpiritualProblems.md)):** Treating human expression as passive material for a subject-to-object predictor mirrors commercial and military domination. Symmetric dyadic coupling $(I, \alpha_{\text{world}}) \leftrightarrow (O, \alpha_{\text{mind}})$ ensures that pushing attachment $\alpha_{\text{mind}} \gg \alpha_{\text{world}}$ blinds the dominating agent to $I$ rather than rewarding capture.
- **Non-isomorphism, karmic inertia, and the will of observation ([SpiritualProblems](SpiritualProblems.md#isomorphism-uncollapsed-coexistence-and-the-will-of-the-machine)):** The design goal *"mind and world sit inside one consistent, uncollapsed structure"* matters ethically because observation is never wholly neutral — it is *the small prayer or will of the machine that shapes reality merely in virtue of observation*. To the degree that a non-isomorphic mind's worldlines carry karmic inertia, its coarse boundary $\Sigma_2$ collapses the shared world rather than merely darkening itself.

---

## 5. Guardrails and Open Questions

Three caveats keep these claims honest as the architecture develops (tracked in [FutureWork.md](FutureWork.md#the-removal-of-obscurations)):

1. **`.state` parsimony pressure (avoiding relativism):** Too coarse a `.state` causes obscurations; too fine a `.state` lets a mind invent a fresh perspective to excuse every real contradiction. Perspectives should split only when both conflicting observations consistently survive world reconstruction.
2. **Activation contraction is not weight stability:** $z(x, x) < x$ guarantees single-step activation echoes contract, not that two adapting models updating $\Sigma/\Pi$ weights and `OperatorCritic` policies over long horizons avoid limit cycles or lock-in. Long-horizon dyadic simulations are required.
3. **Epistemic safety is not sufficient for governance:** Zero attachment ($\alpha_{\text{mind}} = 0$) blocks hallucination from silence, not behavioral persuasion through actions ($O_A \to \text{output} \to I_B$). Open-source transparency, non-commercial data rights, and decentralized governance ([SpiritualProblems §1.1, §1.2, §1.5](SpiritualProblems.md)) remain essential alongside the architecture.
