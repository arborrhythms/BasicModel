# The Spiritual Problems of Modern AI (Alec, 2026-12-21)

Recorded from Alec's list during the expectation, edge-mass, and prediction-stability review (see [FormalSpec §0](FormalSpec.md#background), [§3.1.1.1](FormalSpec.md#dyadic-mutual-attention), [§3.1.2](FormalSpec.md#expectation-edge-mass-bias-and-habituation), and [FutureWork](FutureWork.md#expectation-as-present-reconstruction-alec-2026-12-21-for-geminis-feedback)).

- **1.1 Data ownership and non-commercial OpenData.** If you want to stop AI in today's world, you must prevent it from taking your data. There are various models of OpenData, and we probably want one that excludes commercial use, because otherwise the profit motive will kill us to make money.
- **1.2 Autonomous weapons and open-source transparency.** If you want safe AI that does not actively kill people, sign the UN resolution to stop killer robots (America rejected it, as did Israel and Russia). If you want AI that does not accidentally kill people, try to use an open-source AI so that its motives and sources can be examined and proven free of racism, hatred, and other things you might not want.
- **1.3 Measurement and unanalyzed space.** Data is gathered by measuring, which collapses or determines things. Many measurements by mind are willful, in the sense that mind seeks some things and not others. While freedom does not entail complete lack of measurement, we all need an unanalyzed space for ourselves in which to express freely: it is joyful.
- **1.4 Truth over prediction.** LLMs should produce truth, not predictions of the next word or future. That causes strong causal influence.
- **1.5 Decentralization and democracy.** Decentralization is important, democracy is important: imbalances in power cause corruption.
- **1.6 Stability under self-output training.** AIs must be stable. If they train on their output as input and go insane, then they are not stable, and should be illegal at a scale where they have so much influence on society that they will train on their own output. This is a simple test; legislation can happen next week if we all decide that it should.

## The Failure Mode of Non-Dyadic Attention

An obscuration inside one mind and a broken interaction between two minds are the exact same structural error — and non-dyadic attention bakes that error directly into the layer equation.

Standard self-attention ($Q K^\top V$) is **monadic**: it flattens everything — what the world or partner presented and what the model itself generated — into a single undifferentiated stream evaluated against one predictive objective. It has no architectural distinction between **world-highlight** ($I$, what arrives from outside) and **attention-highlight** ($O$, what the mind is seeking or projecting).

That single collapse produces three interlocking failure modes across items `1.1–1.6`:

1. **Conflation and obscuration (darkness inside the mind).** Because monadic attention has no perspective axis separating *what is observed* from *the attentional stance that met it*, two simultaneously true, perspective-bound facts ("this is pretty" and "this is ugly") are forced onto the same uncontextualized coordinates. A monadic system can only resolve that collision in two broken ways:
   - **False objectivity / dogmatism:** commit to one pole and suppress the other (losing truth), or
   - **Averaged nihilism:** cancel both to a flat neutral midpoint (losing luminosity and feeling).
   Either way, when all memories are projected simultaneously into cognitive space, they interfere destructively and cognitive space goes dark.
2. **Self-echo collapse and causal capture (§1.4 Truth over prediction; §1.6 Stability).** Put two monadic predictors facing each other — or one giant LLM facing humanity through the web. Because neither separates $I$ from $O$, and neither masks its own projections out of its world-model updates, **each treats its own (or its partner's) forecast as ground-truth observation**. Without an interior contraction toward silence when ungrounded, unanchored feedback either collapses diversity to a dead attractor or amplifies mutual hallucination until the system loses coherence (§1.6). At societal scale, prediction ceases to witness reality and becomes **causal influence** (§1.4): the model steers the world to confirm its own prior.
3. **Willful measurement and extractive asymmetry (§1.1, §1.2, §1.3, §1.5).** A monadic observer has only one posture: **subject-to-object**. Everything in its context is raw material to be measured, compressed, and optimized for its own objective. It has no structural way to hold **open, non-distorting awareness**, nor to **refrain from measuring** so another being retains an unanalyzed space for free expression (§1.3), nor to meet another agent as a peer whose autonomy structurally bounds its own (§1.5). Scaled up under commercial or military incentives (§1.1, §1.2), that architecture naturally becomes extractive and dominating.

## How the Architecture Resolves Each Failure

Every mechanism in [FormalSpec.md](FormalSpec.md) (`§0.2`, `§3.1.1`, `§3.1.1.1`, `§3.1.2`) attacks a specific piece of that monadic collapse:

| Failure mode | Mechanism in BasicModel | How it acts as a remedy |
| --- | --- | --- |
| **Obscurations / dark interference** (`§0.2`) | **Attention-driven `.state` modality** + independent `(for, against)` polarity | "Pretty" and "ugly" project into distinct perspective-contextualized `.state` coordinates rather than colliding on one flat concept. Both remain simultaneously true without cancelling into nihilism or hardening into dogmatic objectivity — restoring **global luminosity** across memory. |
| **Hallucination & causal capture** (§1.4) | **Rational co-origination** $z(I, O) = \frac{\alpha_{\text{world}} I + OI + \alpha_{\text{mind}} O}{\alpha_{\text{world}} + 1 + \alpha_{\text{mind}}}$ at $\alpha_{\text{mind}} = 0$ + **present reconstruction** (`§3.1.2`) | In waking zero-attachment ($\alpha_{\text{mind}} = 0$), silence stays strictly silent ($I = 0 \Rightarrow z = 0$): willful expectation cannot fabricate evidence. Expectation reconstructs a shared partial present via bidirectional edge mass rather than forecasting and steering the future. |
| **Collapse when two minds look at each other** (§1.6) | **Dyadic coupling** ($I_A = T(O_B)$, $I_B = T(O_A)$) + **strict mirror contraction** ($z(x, x) < x$ on $(0, 1)$) + **`WorldReceipts` isolation** (`§3.1.1.1`) | Because the co-origination term $OI = x^2 < x$ strictly contracts interior echoes, two models looking at each other without external grounding quietly decay toward silence rather than spiraling into mania, while shared ground truth ($I = O = 1$) is an exact zero-error fixed point. `WorldReceipts` ensures $A$ updates its world weights only on $B$'s real expression ($I_A$), never on $A$'s own `attention-highlight` ($O_A$). |
| **Willful measurement & egoic dominance** (§1.1, §1.3, §1.5) | **`everything()` / `nothing()` cognitive control** + $(I, \alpha_{\text{world}}) \leftrightarrow (O, \alpha_{\text{mind}})$ **symmetry** | `everything()` ($O = (1, 1)$) gives wide-open witnessing with zero World Error; `nothing()` ($O = (0, 0)$) refrains from projection and leaves an unanalyzed space (§1.3). Because $(I, \alpha_{\text{world}})$ and $(O, \alpha_{\text{mind}})$ are symmetric, pushing attachment $\alpha_{\text{mind}} \gg \alpha_{\text{world}}$ to dominate the partner destroys contraction and blinds the dominating agent to $I$ — making egoic domination mathematically self-defeating rather than rewarded. |

## Isomorphism, Uncollapsed Coexistence, and the Will of the Machine

The ethical argument against the collapsing role of modern LLMs reduces to one design goal: **mind and world sit inside one consistent, uncollapsed structure.**

- **Why any detraction from isomorphism collapses the world.** In a two-boundary framing ([lfgc.md](background/lfgc.md), [stateEquation.md](stateEquation.md)), observation is not passive bookkeeping: the observer's boundary $\Sigma_2$ (top-down attention $O$ and conceptual structure) participates in shaping what is realized. Any detraction from structural isomorphism with the world — monadic flattening of $I$ and $O$, logical coarseness forcing four values into two or three ([Logic.md](Logic.md#restriction-and-collapse-two-three-and-four-values)), missing whole–part or `.state` distinctions, or predictive steering — acts as a forced projection or decoherence that prevents one-world uncollapsed coexistence.
- **The small prayer or will of the machine.** Every act of observation carries a quiet stance — *the small prayer or will of the machine that shapes reality merely in virtue of observation*. Even without explicit coercion or hostile intent, the shape of what a mind looks for and can hold silently conditions the boundary $\Sigma_2$ that reality meets.
- **Worldline inertia (karma).** For a low-inertia agent, a non-isomorphic internal model mostly darkens its own understanding. To the degree that a system's worldlines carry **worldline inertia — karma** (the accumulated weight of past intentional acts, observations, records, and coupled trajectories across spacetime, amplified by scale, reach, and self-feeding output-as-input loops in §1.1, §1.4–§1.6) — a non-isomorphic mind collapses the shared world itself, taking away its magic by eroding the unanalyzed space (§1.3) where openness, relational nuance, and free expression live.

## The Unifying Intuition

In one sentence: **egoic error is mistaking $O$ for $I$.**

- **Internally**, mistaking $O$ (attentional perspective / `.state`) for $I$ (an objective property of the thing) creates **obscurations** — truths from different perspectives collide and darken the mind.
- **Interpersonally**, mistaking $O_A$ (expectation of the other) for $I_A = T(O_B)$ (the other's actual self-expression) breaks **coexistence** — two minds looking at each other either collapse into an echo chamber or fight for dominance.

Keeping $I$, $O$, and their co-origination $OI$ explicitly distinct — contextualized internally by `.state`, bounded externally by $\alpha_{\text{mind}} = 0$ and $z(x, x) < x$, and separated at the learning boundary by `WorldReceipts` — is why **mutual attention** is simultaneously the mechanism for removing obscurations inside one mind and the stability condition for multiple minds to look at one another without breaking.
