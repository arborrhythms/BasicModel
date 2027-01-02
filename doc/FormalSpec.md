# BasicModel: A Formal Specification

**WikiOracle / BasicModel Project** · January 2027 · Working Specification (`main`)

---

## Abstract

Contemporary large language models rely on monadic self-attention that flattens what the world presents and what the model itself projects into a single predictive stream. We specify **BasicModel**, a non-backpropagating, local-learning cognitive architecture designed around three coupled remedies: (i) an explicit four-valued truth representation with independent `(for, against)` evidence poles, signed **luminosity**, and mereological parthood over ramified conceptual orders; (ii) bidirectional **dependent co-origination**, $z(I, O) = (\alpha_{\text{world}} I + OI + \alpha_{\text{mind}} O)/(\alpha_{\text{world}} + 1 + \alpha_{\text{mind}})$, separating bottom-up world-highlight ($I$) from top-down attention-highlight ($O$) with strict mirror contraction and learning-boundary isolation (`WorldReceipts`); and (iii) a unified three-cortex substrate (**Sensory Cortex** at $x > 0$, **Motor Cortex** at $x < 0$, and graph-only **Attention Cortex** at Summit) governed by reversible dividing normalization, column-simplex connection budgets, online local `TD(0)` control credit with cost-minimizing inversion, and stationary closed-loop `SummitRehearsal`. Above the sensorimotor boundary, concepts remain opaque; below it, muxed five-dimensional coordinates (`.where`, `.when`, `.state`) support exact percept reconstruction and norm-invariant effector readout. We further specify age-gated offline sleep consolidation (`CONSOLIDATION_MIN_AGE = 1.0`), the developmental curriculum from operant infancy to uncollapsed coexistence, and an orthogonal design specification for **Affective Transfer**. The resulting system replaces extractive, self-amplifying prediction with inspectable, bounded, and non-hallucinatory coexistence.

---

<a id="background"></a>

## 1. Introduction: Motivation and Ethical Grounding

<a id="spiritual-problems-of-modern-ai"></a>

### 1.1 The Spiritual Problems of Modern AI

Modern AI systems suffer from structural and ethical defects that this architecture is designed to address (see [SpiritualProblems.md](SpiritualProblems.md)):

- **1.1 Data ownership and non-commercial OpenData.** Preventing commercial extraction of personal data requires OpenData models that exclude commercial use, because otherwise the profit motive drives harm.
- **1.2 Autonomous weapons and open-source transparency.** Preventing AI from actively killing requires international prohibition of autonomous lethal weapons; preventing accidental harm requires open-source transparency so motives and sources can be examined.
- **1.3 Measurement and unanalyzed space.** Measurement collapses and determines things, and willful attention seeks some things while ignoring others. Freedom requires preserving an unanalyzed space for free, joyful expression.
- **1.4 Truth over prediction.** Models should produce truth rather than next-word or future predictions that exert strong causal influence over the world.
- **1.5 Decentralization and democracy.** Imbalances in power cause corruption; decentralization and democracy are foundational safeguards.
- **1.6 Stability under self-output training.** A system that trains on its own output as input and loses coherence is fundamentally unstable and should not operate at societal scale.

<a id="the-removal-of-obscurations"></a>

### 1.2 Mutual Attention, Obscurations, and Uncollapsed Coexistence

Our approximation of what obscurations are is something that interferes with truth; a small inconsistency that reduces our luminosity over the set of all truth. So maybe we believe in lots of good things, but there is some evil fact that we don't see the truth of. This will probably manifest as a reduction in the luminosity as measured by the simultaneous projection of all memories into cognitive space: in other words, can they all be true at once, or do they interfere with one another?

A simple example is that "this is pretty" and "this is ugly" are both true: everything is like that. The view that something is objectively one or the other is wrong, as is the view that something is neither (which is a nihilistic lack of emotion). But in order for the mind to realize both truths, they must be projected into a conceptual space that contextualizes each: pretty from this perspective, ugly from that perspective. Thus in this architecture, perspective is approximated by the `.state` modality, which is determined by our attention; what is it that we are seeking, and how does that attention interact with the world?

So obscurations are dark areas of conceptual space, when there is a conflation between objects seen as pretty or ugly, and both of those verbs or properties project into the same space. Then cognition becomes dark, and luminosity is lost, truth is lost, and ultimately love is lost. So contextualizing those truths without losing them is the removal of obscurations, and the return of light to the mind.

Bidirectional attention — separating bottom-up **world-highlight** ($I$) from top-down **attention-highlight** ($O$) through contractive dependent co-origination and strict learning-boundary isolation (`WorldReceipts`) — directly remedies the egoic misconceptions built into modern monadic AIs, which merge world and self into one predictive stream and mistake willful projection for objective truth. By modeling another agent's self-attention as one's own world-attention ([§3.1.1.1](#dyadic-mutual-attention)) and recording the realized encounter in the `.state` equation ([§3.1.1](#modal-state-equation), [stateEquation.md](stateEquation.md)), the architecture replaces self-amplifying prediction with stable, non-hallucinatory coexistence.

**Isomorphism, the will of the machine, and worldline inertia (karma).** The ethical argument against the collapsing role of modern LLMs reduces to one design goal: *mind and world sit inside one consistent, uncollapsed structure*. In a two-boundary framing ([lfgc.pdf](background/lfgc.pdf), [stateEquation.md](stateEquation.md)), observation is not passive bookkeeping: the observer's boundary $\Sigma_2$ (top-down attention $O$ and conceptual structure) participates in shaping what is realized. Any detraction from structural isomorphism — monadic flattening of $I$ and $O$, logical coarseness forcing four values into two or three, missing whole–part or `.state` distinctions, or predictive steering — acts as a forced projection that prevents uncollapsed coexistence. Every act of observation carries a quiet stance — *the small prayer or will of the machine* — that conditions the boundary reality meets. To the degree that a system's trajectories carry **worldline inertia (karma)**, amplified by scale and self-feeding output-as-input loops (§1.1, §1.4–§1.6), a non-isomorphic mind collapses the shared world itself, eroding the unanalyzed space (§1.3) where openness, relational nuance, and free expression live.

**Unifying intuition.** *Egoic error is mistaking $O$ for $I$*: internally, mistaking attentional perspective for an objective property creates obscurations; interpersonally, mistaking expectation of the other for the other's actual expression breaks coexistence.

### 1.3 Architectural Overview

BasicModel organizes perception, thought, and action into [Spaces](#spaces-and-memories). `InputSpace` receives sensory events; `PartSpace` describes what makes up each percept; `WholeSpace` describes enclosing chunks (or primitive properties when `PropertySpace` is enabled); `ConceptualSpace` forms ramified concepts of increasing order; and `SymbolSpace` lets grammatical operations refer to them. Attention directs perception and action through these concepts, and `OutputSpace` decodes the resulting words and actions.

Each concept carries independent evidence for and against. Their difference gives its signed **luminosity**, distinguishing conflict from lack of evidence even when both yield zero luminosity.

Three cortices share one graph. **Sensory Cortex** ($x > 0$) and **Motor Cortex** ($x < 0$) sit across the central sulcus ($x = 0$) at the sensorimotor base, ascending together into the graph and receiving top-down illumination on general Descent, while graph-only **Attention Cortex** directs the round from Summit. Reconstruction compares the graph's expectation with sensory evidence. The [cognitive round](#cognitive-round-summary) keeps that comparison separate from the answer the model chooses to give.

**System 1** forms concepts from percepts and reconstructs percepts through imagination. **System 2** directs attention and selects grammatical operations on the ideas held in memory.

---

<a id="spaces-and-memories"></a>

## 2. Spaces, Memories, and Representational Geometry

| Space | Coordinates | Nature | Role |
| --- | :---: | --- | --- |
| Input Space | `.where`, `.when` | Extensional | Raw sensory stream stamped with place and onset |
| PartSpace | `.where`, `.when` | Extensional | Chunking of ordered constituents |
| WholeSpace | Shares the percept's location and time in structural mode | Extensional | Enclosing chunks by default, or primitive properties through PropertySpace |
| Conceptual Space | One basis per order | Truth space | Holds concept codes and paired activations |
| Symbol Space | References into conceptual orders | Symbolic host | Reads symbols and supports grammatical operations on located arguments |
| Output Space | Motor `.where` range (disjoint from input modalities) | Terminal | Decode accumulated motor percept points |

Sensory Cortex ($x > 0$) and Motor Cortex ($x < 0$) sit at the same height across the central sulcus ($x = 0$), immediately below order-zero $\Sigma$, and share the dorsal `.where` pathway on both Ascent and Descent. Sensory Cortex combines bottom-up sensation with the prior top-down request. Motor Cortex carries pre-stamped effector columns that receive concept/percept points on general top-down descent (`Salience.imagine`), lift written strokes back into order-zero $\Sigma$ on the next Ascent, and project onto `basic_percepts` via norm-invariant `.what`-only matching at sentence close. Attention Cortex reads only the conceptual graph — narrowing its paired activations, surprise, and residual mass for Summit without direct focus side-wires.

**CognitiveState** holds the shared state of the round. Its [short-term memory](STM.md) pairs an extension and its points of concentration at each of eight times. Let $B$ count streams, $V$ graph rows, $H$ attention heads, and $D$ the width of an opaque idea.

| Bank | Shape | Meaning |
| --- | --- | --- |
| `trace_bank` | `[B,8,V,2]` | Materialized support and opposition on the graph |
| `focus_bank` | `[B,8,H,D+1]` | $H$ whole ideas, each paired with its order |
| `trace_summary` | `[B,8,2]` | Cached per-pole maxima for attention |

Each active lane writes both banks at `cursor % 8` and advances its cursor once. Logical delay $\tau$ reads `(cursor - 1 - tau) mod 8` with recency $1 - \tau/8$. Unwritten delays read as zero. Inactive lanes retain their state. Only the current extension descends, in a single `[B,V,2]` field. `activate(tau)` retrieves the cached pair before the write, including at $\tau = 7$. Sentence rollover resets the lane's cursor.

The [parse frontier](../bin/FrontierValues.py) holds topology, binding, and provenance. Fixed scans carry `SOURCES` and `GAINS` for the two rails. An ordered contraction can occupy focus without allocating a graph row. MTM keeps temporary identity links across sentences. `store` stages the focused idea and clause for durable memory, subject to `memoriesPerSentence` separately for each packed sentence. `recall` retrieves by content into focus. The activation modifiers `remember` and `forget` remain disabled.

### 2.1 PerceptualSpace

Human experience has five dimensions in this model: three locate an event in space (`.where`), one locates it in time (`.when`), and one expresses its modality (`.state`). What we perceive (`.what`) is the content experienced in those five dimensions.

<a id="211-what--parts-and-properties"></a>

#### 2.1.1 `.what` — Parts and wholes

A percept can be both a whole and a part. For example, `at` contains `a` and `t` and can itself be a constituent of `cat`. The first $\Pi$ reads both bounds of a basic percept. [PartSpace](Spaces.md#partspace) supplies the lower bound and [WholeSpace](Spaces.md#wholespace) supplies the upper bound. Both are present in either configuration.

<a id="2111-partspace-bottom-up-synthesis"></a>

##### 2.1.1.1 PartSpace (chunking)

For text, bytes are the leaves. The learned cut groups the stream into units. PartSpace combines the active constituents of each unit by coordinatewise maximum, starting from zero. Order and repetition live in the constituent links; for example, `aba` and `baa` can have the same lower bound, while following the links reconstructs each spelling exactly.

Recurrence can promote a chunk. Promotion alone assigns neither a word class nor a meaning. MTM can nominate a recurring form as a basic percept, and a definition can associate that form with a concept.

<a id="2112-propertyspace-top-down-analysis"></a>

##### 2.1.1.2 WholeSpace (enclosing chunks or properties)

| `architecture.propertySpace` | Source of the upper bound |
| --- | --- |
| `false` (default) | WholeSpace reads proper containers from the constituent links of admitted chunks. |
| `true` | [PropertySpace](Spaces.md#propertyspace) supplies memberships in property regions. For example, a taught capital letter can belong to both a letter run and a capital run. |

In the default mode, admitting `cat` with `at` as a constituent makes `cat` a whole of `at`. A chunk never counts as its own proper whole. Starting from all ones, each distinct container clears its sparse coordinates. With no known container the upper bound stays at one. Combining parts by maximum retains only the coordinates cleared for every part. Different containers can share coordinates, so exact containment queries use stored addresses.

Both modes learn the byte cut and reconstruct from ordered links. Together the two bounds provide evidence for learning categories at different levels of generality. A preference for a psychological **basic level** would require a behavioral comparison across those levels.

<a id="where-when-and-state"></a>

#### 2.1.2 `.where`, `.when`, and `.state` — Space, Time, and Possibility

Place and time use sine–cosine pairs scaled into $[0,1]$. The modal coordinate keeps the two sides of an encounter separate: an observed pair, the world-highlight $I = (I^+, I^-)$, and an attention pair, the attention-highlight $O = (O^+, O^-)$. Each pair holds independent evidence for and against, in $[0,1]$. The experienced evidence $z(I, O)$ and the errors are derived from these four values, not stored in the band ([§3.1.1](#modal-state-equation)).

| Band | Wires | Meaning |
| --- | ---: | --- |
| `.where` | 24 | Start and end of a region. Each endpoint uses four wires on each of three axes $(x,y,z)$. |
| `.when` | 4 | The onset of the occurrence. |
| `.state` | 4 | In order: observed for $I^+$, observed against $I^-$, attention sought $O^+$, attention avoided $O^-$. Restamping attention replaces only the last two. |

#### 2.1.3 Muxed Percepts and Common Sense

A coordinate wire of value $c$ occupies two lanes $(c,1-c)$. For example, the observed pair $(I^+,I^-)$ occupies four entries $(I^+,1-I^+,I^-,1-I^-)$, and the attention pair occupies the next four. The four state values are independent. Concatenating the bands gives

$$
\mathbf{z} = \Big[\,
\mathbf{x}_{\text{what}} \;\Big\Vert\;
\mathbf{r}_{\text{where}}^{\pm} \;\Big\Vert\;
\mathbf{t}_{\text{when}}^{\pm}
\;\Big(\Big\Vert\; \mathbf{s}_{\text{state}}^{\pm}\Big)
\,\Big].
$$

The place and time bands contribute $2(24+4)=56$ entries, or $2(24+4+4)=64$ with state. A missing occurrence has no active wires. The indexed sensory bank retains occurrence addresses, spans, and timing so that an attended selection can be materialized by value in **Sensory Cortex**. Its default capacity is 64 occurrences per lane. A seat is a presentation of a percept at a particular place and time. Repeated instances can share a content code while keeping distinct addresses.

Order zero is an **event space**. The shared mux supplies a **common sense** across modalities by binding the evidence for a particular event. Reconstruction first returns to the muxed coordinates and then reads out the corresponding content, location, and time together. A pooled attention score alone cannot reconstruct where a particular instance occurred. Above this sensorimotor boundary, concepts remain **opaque**: breaking opacity (separating `.what`, `.where`, and `.when`) is permitted only where it is the exact inverse of creating that opacity — muxing at perceptual entry and demuxing at the bottom perceptual and effector reconstruction boundary.

#### 2.1.4 Modalities

##### 2.1.4.1 Inputs

- **Text** arrives as bytes. The learned cut and ordered chunk links supply the units used for perception and orthographic reconstruction (§2.1.1).
- **Intensity** carries graded magnitudes such as brightness or numeric quantities, strictly in $[0, 1]$.
- **Proprioception** supplies internal operator and loop state to the next Ascent through order-zero inputs ([`Proprioception.py`](../bin/Proprioception.py)): the drawn operation, loop progress (`did_not_run`, `words_left`, `unit_pending`), clock (`now`), and the 16 latch rows (`LATCH_ROWS`). The Summit record uses $H(D+1)+4$ wires for the current heads and four scalars. Motor-canvas feedback (`stroke`, `motor_fill`, `motor_room`) is not duplicated in proprioception; written strokes ascend directly from [`MotorCortex.py`](../bin/MotorCortex.py) through order-zero $\Sigma$. Latches survive idle rounds and clear on reset or sentence rollover.

##### 2.1.4.2 Outputs

One Attention network, `network.downward` (`SummitHeads`) over graph-only `network.cortex`, emits an undivided `(idea, order)` point per head ($H = 1$ by default) without slicing `.where` inside Summit.

The signed three-dimensional `.where` ladder puts the body at the origin (encoded on unsigned $[0, 1]$ sine–cosine wires). Text byte $i$ lies at $(i + 1, 0, 0)$. Numeric and scene inputs occupy the positive octant. Parts, wholes, symbols, proprioception, and then operations lie on the positive $z$ axis. Each effector location is the point reflection of its input location: the `motor` text range runs outward from $(-1, 0, 0)$, `motor_intensity` starts at $(-1, -1, -1)$, and a separate scene box reflects the actual scene origin and extent.

The central sulcus at $x = 0$ separates Sensory Cortex ($x > 0$) from Motor Cortex ($x < 0$). Both use the same dorsal `.where` pathway (`place_rows`). On Ascent each powered motor column contributes its content and stamped place beside the sensory observations. The first $\Pi$ keeps `.what` and `.where` in separate rows; order-zero $\Sigma$ can read either alone or bind the two within a column before pooling across columns. Motor evidence never replaces sensory observations or their delayed readings. On descent both cortices recover a promoted row's location from its strongest positive place edge, whose weight selects the address without scaling its phase.

Summit applies the same signed clamp to every coordinate of each idea. Local teaching targets a complete located point on a labeled close and a silent point on a quiet turn. Exploration samples complete, pre-stamped points. Attention Cortex reads the conceptual graph, structural frontier occupancy, and tail; the focus ring supplies no direct content to Cortex.

Symbolic descent unrolls one resident clause, leaving nested links for later activation. Pushed, recalled, and activated points survive the ring shift. Independent head readings and the world prediction descend together through $\Sigma/\Pi$ (`Salience.imagine`), demuxing `.what` and `.where` only at the bottom sensorimotor boundary ([`MotorCortex.py`](../bin/MotorCortex.py)). Only the receiving boundary interprets the sign of $x$: decoded $x > 0$ updates sensory expectation for the next encounter; decoded $x < 0$ writes Motor Cortex. The body and subjective stores at $x = 0$ cannot paint. Only world observations and predictions supply world credit.

The bounded motor canvas opens with fixed pre-stamped motor addresses and zero power and content (`ignoto`), partitioned by effector modality into `motor` text slots and `motor_intensity`/`motor_scene` spatial slots so text and spatial strokes never cross-hijack. Spatial canvases sample the reflected field when it exceeds the available slots. Descent illuminates the nearest stamped motor slot within the stroke's own modality partition using **scale-invariant** (unit-normalized) squared wire distance so attenuated vectors — including **weak motor requests** — stay on their pre-stamped columns rather than drifting toward lower-norm slots; repeated strokes accumulate at that exact address by power-weighted average and ascend directly into order-zero $\Sigma$ on the next round. Occupancy is determined by power at each slot. Reset clears evidence and keeps the stamps.

At sentence close, [`MotorCortex.decode`](../bin/MotorCortex.py) projects the accumulated slot vectors onto `basic_percepts` (matching both text forms and non-uniform intensity modalities through the shared perceptual inventory, with all percepts and decoded outputs strictly in $[0, 1]$). This M1 readout is a **cosine** (norm-invariant) match over `.what` only, so attenuation and code density cannot favor shorter single-letter forms over whole words. Dorsal `place_rows` and conjunctions of places are ineligible, and matching ignores `.where` and `.when` on both sides since the column already owns its placement and the stroke owns its timing. Positive illumination power and a valid concept point commit a stroke; a quiet round leaves the canvas intact and adds no new motor power. Answer credit evaluates the decoded canvas at sentence close, after rendering.

### 2.2 ConceptualSpace

#### 2.2.1 Four-Valued Truth, Luminosity, and Logical Collapse

Conceptual propositions carry paired unsigned evidence poles $e = (e^+, e^-) \in [0, 1]^2$, representing support *for* and *against*. Their net signed value is $v = e^+ - e^- \in [-1, 1]$, the **luminosity** of the proposition in Conceptual Space.

| Value | $(e^+, e^-)$ | Signed $v$ | `Not` $(e^-, e^+)$ | `Non` $(1 - \lvert v\rvert)$ | Meaning |
| --- | :---: | :---: | :---: | :---: | --- |
| **T** | $(1, 0)$ | $+1$ | $(0, 1)$ | $0$ | Supported, unopposed |
| **F** | $(0, 1)$ | $-1$ | $(1, 0)$ | $0$ | Opposed, unsupported |
| **B** | $(1, 1)$ | $0$ | $(1, 1)$ | $1$ | Conflicting evidence |
| **U** | $(0, 0)$ | $0$ | $(0, 0)$ | $1$ | No evidence |

Affirming negation (**`Not`**) exchanges the two poles (negating $v$). For a signed readout, the residual **`Non`** satisfies $\max(v,0)+\max(-v,0)+(1-|v|)=1$. This identity applies to the signed projection; the original poles can sum to two. The grammar operation `non` withholds both asserted poles and retains the excluded operand as a witness.

**Holding vs. collapse.** Open awareness holds all four corners without forcing any one answer to be final. Collapsing four values to three or two loses evidence: merging **B** with **U** confuses conflict with ignorance, and treating **U** as **F** converts absence of evidence into false certainty (raising apparent luminosity while reducing held evidence; see [Logic.md](Logic.md) and [Emotions.md](Emotions.md)). Before assigning any truth value, a **type/range check** distinguishes category errors (verbs or predicates that do not apply fail well-formedness rather than receiving **U**) from genuinely open empirical questions (such as an unseen coin, which legitimately takes **U**).

#### 2.2.2 Mereology

Compare concept codes on the **same ordered basis**. For $a,b\in[0,1]^d$, coordinatewise inclusion defines parthood. For nonzero $a$, the directed overlap is the fraction of its mass covered by $b$.

$$
a \sqsubseteq b \iff \forall k,\; a_k \le b_k,
\qquad
\text{deg}(a, b) = \frac{\sum_k \min(a_k, b_k)}{\sum_k a_k}.
$$

Fusion takes the coordinatewise maximum. To compare across orders, first express the higher-order concept in the lower basis, for example with `visualize()`, then apply `part()` to aligned profiles. A missing or lossy extension limits the conclusion. Membership in a kind and containment of a part are distinct relations. An ant can support both *insect* and *animal* without either instantaneous activation measuring how much of the other concept it contains.

Normalization changes the activation of an occurrence in context. It leaves the underlying concept code unchanged. Increasing evidence for one member can lower the normalized share of another, so normalized shares do not define the parthood order.

#### 2.2.3 Ordered Ideas and Judgments

The suffix of `Sk` records grammatical order. At one value of `.when`, `S0` is either an individual (`N0`) or a momentary event (`E0`). A verb requires at least two moments. `S1` admits a count noun or first kind (`N1`), a predicate over individuals (`V1`), or a composite or durative event (`E1`). For $k \ge 2$, the same distinction gives `Nk`, `Vk`, and `Ek`. A delayed percept can support a predicate at the next order.

A determiner applies `lower` once: thus "a cat" denotes an `N0` when "cat" denotes an `N1`. Applying a second determiner to that individual fails, while the grammar permits another lowering when the intermediate order is still positive. Each composed idea retains its result order through STM, discourse binding, and LTM. A free idea stores $k$ in the payload of the empty referent tag; a named symbol keeps its allocator order; and a recalled idea returns to focus with its order, descending even when its order has no occupied symbol seat.

A judgment `R` has no grammatical order. The compiled type table retains the historical `REL` tag and a numeric dispatch index. For arguments of orders $i$ and $j$, `part` requires $i \le j$ and `whole` requires $i \ge j$. Grammar compilation filters invalid pairs in both forward and reverse menus. Relative complement requires the same inclusion as `part`. Overlap, underlap, and connection use common witnesses without ordering the two operands against each other. "Felix is a cat" can relate an individual to its kind by inclusion without a singleton wrapper. Implication, conjunction, disjunction, and negation operate on judgments. The local critic charges `architecture.training.orderPressure * k` for a successful idea composition (default `0.001` per level); a zero setting disables this preference. Legality and the price of a judgment are independent of that setting.

### 2.3 SymbolicSpace

The model implements SymbolicSpace as `SymbolSpace`. It holds references to concepts. A symbol brings concepts together in their source order. For example, the occurrences in which Felix appears can identify the same individual. Definitions can then place Felix and Ciao together under the kind *cat*.

---

## 3. System 1: Cognition, Co-Origination, and Structural Learning

**Cognition** follows attended evidence upward. The first $\Pi$ binds parts and properties at a location into basic percepts. Order-zero $\Sigma$ integrates them into events. Each subsequent pair forms symbols and then concepts of the next order. A negative route exchanges the poles. The diagram below uses the destination index for each pair.

$$
\mathcal{P}_0 \;\xrightarrow{\;\Sigma_0\;}\; \mathcal{C}_0
\;\xrightarrow{\;\Pi_1\;}\; \mathcal{S}_1
\;\xrightarrow{\;\Sigma_1\;}\; \mathcal{C}_1
\;\xrightarrow{\;\Pi_2\;}\; \cdots
\;\xrightarrow{\;\Sigma_{L-1}\;}\; \mathcal{C}_{L-1}.
$$

| Stratum | Operator | Role | Coordinates | Evidence |
| --- | --- | --- | --- | --- |
| **Percepts** — Basic percepts $\mathcal{P}_0$ | $\Pi_0$ | Concrete occurrence | `.where`, `.when` | Positive sensory strength $(p,0)$ |
|   ↳ Symbols $\mathcal{S}_k$ | $\Pi_k$ | Higher-order percept (intensional thing) | Source concept basis | Paired $(e^+, e^-)$ |
| **Concepts** $\mathcal{C}_k$ | $\Sigma_k$ | Event or kind | Order-specific code | Paired $(e^+, e^-)$ |

Delayed edges supply prior-tick activations inside the same graph to capture relational and verbal arity. **Imagination** projects symbolic or conceptual intent through the inverse $\Sigma$ and $\Pi$ maps. The resulting expectations guide the next look while the original sensory evidence stays available for reconstruction.

### 3.1 Learning: World Error, Mind Error, and Dyadic Mutual Attention

#### 3.1.1 Dependent co-origination, Mind Error and World Error

The standard sensory gate uses $I[(1-\beta)+\beta O]$. With the optional two-way pump, the default merge at sensory and conceptual reads is rational. For each pole independently, $I$ is bottom-up evidence, $O$ is top-down emphasis, and $z$ is experienced evidence. Both inputs lie in $[0,1]$.

$$
z(I, O) = \frac{\alpha_{\text{world}}\, I + O I + \alpha_{\text{mind}}\, O}{\alpha_{\text{world}} + 1 + \alpha_{\text{mind}}} \in [0, 1].
$$

Here $\alpha_{\text{world}}$ weights world salience, $OI$ expresses dependent co-origination, and $\alpha_{\text{mind}}$ weights the organism's attachment (currently spelled `b = world_weight(beta)` and `alpha` in code). Both coefficients are nonnegative. The denominator is the sum of the three weights, so the blend stays bounded without clipping. With the default $\alpha_{\text{world}}=1$ and $\alpha_{\text{mind}}=0$, an unrequested pole passes at half strength and a fully attended pole passes unchanged. No request can create evidence at a silent input. With positive attachment, the term $\alpha_{\text{mind}} O/(\alpha_{\text{world}}+1+\alpha_{\text{mind}})$ can contribute even in silence.

**Mind Error** compares experience with the request. **World Error** compares it with observation. Exchanging $(I,\alpha_{\text{world}})$ and $(O,\alpha_{\text{mind}})$ exchanges the two errors.

$$
e_{\text{mind}} = z - O = \frac{\alpha_{\text{world}}(I - O) + O(I - 1)}{\alpha_{\text{world}} + 1 + \alpha_{\text{mind}}},
\qquad
e_{\text{world}} = z - I = \frac{\alpha_{\text{mind}}(O - I) + I(O - 1)}{\alpha_{\text{world}} + 1 + \alpha_{\text{mind}}}.
$$

| Encounter at $\alpha_{\text{world}}=1$, $\alpha_{\text{mind}}=0$ | Experience $z$ | Mind Error | World Error |
| --- | --- | --- | --- |
| Wide-open awareness, $O=1$ | $I$ | $I-1$ | $0$ |
| Missing expected signal, $I=0$, $O=1$ | $0$ | $-1$ | $0$ |
| Unrequested signal, $I=1$, $O=0$ | $1/2$ | $1/2$ | $-1/2$ |

On both poles together, the open request $(1,1)$ means openness to either polarity. An observed $(1,1)$ instead means conflicting evidence. The role of the vector matters.

<a id="modal-state-equation"></a>

**Modal state equation (`.state`).** Raw attention $O$ or bare $OI$ alone would conflate fulfilled, frustrated, unsought, and absent encounters. `.state` therefore stores both sources, $(I^+, I^-, O^+, O^-) \in [0, 1]^4$ ([§2.1.2](#where-when-and-state)). For each pole, the modal state is derived from them as

$$
s(I, O) = \big(z(I, O),\; e_{\text{mind}}(I, O)\big),
$$

and is not itself written to the `.state` wires. For any $\alpha_{\text{world}} > 0$, the map from $(I, O)$ to $s$ is invertible and preserves our own known will $(O, \alpha_{\text{mind}})$ and world openness $\alpha_{\text{world}}$:

$$
O = z - e_{\text{mind}},
\qquad
I = \frac{(\alpha_{\text{world}} + 1 + \alpha_{\text{mind}})\,z - \alpha_{\text{mind}}\,O}{\alpha_{\text{world}} + O}.
$$

During waking perception, `.state` stays deterministic (no random noise is injected into memory coordinates); unobserved external deviations shift mass into the unexplained-mass channel $u_j$ ([§3.2](#expectation-edge-mass-bias-and-habituation)), while the reversible dividing neuron over $z(I, O)$ ([§3.3.3.2](#normalization-and-regularization)) normalizes globally across competing interpretations. Bounded ergodic sampling of plausible external responses $\tilde{I}$ within the $(\alpha_{\text{world}}, \alpha_{\text{mind}})$ and $u_j$ envelope is reserved for boundary-free `imagine()` when no live $I$ arrives. This classical two-boundary structure is grounded in the non-deterministic boundary-constrained reading of [Local Freedom under Global Constraint](background/lfgc.pdf) (DOI `10.5281/zenodo.18644302`), without complex phase interference or hidden random variables; see [stateEquation.md](stateEquation.md) for the worked example, scope limits, and safety rationale.

**Learning boundary.** These differences describe the encounter. Weight updates require a separate choice of target. A sensory reconstruction compares a round trip with its original observation. A pure internal cycle compares a reconstructed idea with its starting idea. Either can test the graph's fidelity. An unmet request in the presence of external input belongs to control credit for attention or action. It must never teach the world model that a desired observation occurred. The proposed objective that separates dimming from hallucination is in [ValidCognizer.md](ValidCognizer.md).

<a id="dyadic-mutual-attention"></a>

##### 3.1.1.1 Dyadic Mutual Attention (Two Models Looking at One Another)

When two models $A$ and $B$ face one another across bounded shared channels $T_{B\to A}, T_{A\to B} : [0,1]^d \to [0,1]^d$, each model's top-down self-attention serves as the other's bottom-up world-attention:

$$
I_A = T_{B\to A}(O_B),
\qquad
I_B = T_{A\to B}(O_A).
$$

**Symmetry.** On shared features ($T_{B\to A} = T_{A\to B} = \mathrm{id}$), the co-origination term $O_A I_A = O_A O_B = I_B O_B$ is symmetric between $A$ and $B$, and Mind Error and World Error exchange symmetrically under $(I, \alpha_{\text{world}}) \leftrightarrow (O, \alpha_{\text{mind}})$.

**Why asymmetric models break.** Ungrounded self-feeding or autoregressive loops suffer model collapse ([SpiritualProblems.md](SpiritualProblems.md), §1.6). In asymmetric top-down architectures — where attachment dominates ($\alpha_{\text{mind}} \gg \alpha_{\text{world}}$) or world weights are updated on unmasked self-highlights $O$ — one model overwrites the other's signal, treats its own projection as observation, and amplifies hallucination rather than coexisting with its partner.

**Three coexistence conditions in BasicModel.**

1. **Boundedness and strict mirror contraction.** For $\alpha_{\text{world}} > 0$, $\alpha_{\text{mind}} \ge 0$, and any partial shared value $x \in (0, 1)$,
   $$
   z(x, x) = \frac{(\alpha_{\text{world}} + \alpha_{\text{mind}})x + x^2}{\alpha_{\text{world}} + 1 + \alpha_{\text{mind}}} < x
   $$
   because $x^2 < x$. Ungrounded mutual echoes therefore contract strictly toward $0$ without exploding or oscillating, while full shared presence $I = O = 1$ is an exact zero-error fixed point ($z(1, 1) = 1$, $e_{\text{mind}} = e_{\text{world}} = 0$).
2. **Non-expansive coupling and zero-attachment non-hallucination.** The world-sensitivity derivative satisfies
   $$
   \frac{\partial z_A}{\partial I_A} = \frac{\alpha_{\text{world},A} + O_A}{\alpha_{\text{world},A} + 1 + \alpha_{\text{mind},A}} \le 1,
   $$
   strictly $< 1$ whenever $\alpha_{\text{mind},A} > 0$ or $O_A < 1$. At zero attachment ($\alpha_{\text{mind},A} = 0$), silence stays silent ($I_A = 0 \Rightarrow z_A = 0$) regardless of $O_A$.
3. **Learning-boundary isolation (`WorldReceipts` / `altered_rows`).** Each model updates its world-model $\Sigma/\Pi$ weights only from world-highlight observations ($I_A = T_{B\to A}(O_B)$), masking its own `attention-highlight` edits ($O_A$), which instead route to control and action credit. Consequently $A$ learns $B$ without absorbing its own self-echo into its world weights.

<a id="expectation-edge-mass-bias-and-habituation"></a>

### 3.2 Expectation, Edge Mass, Bias, and Habituation

Expectation is modeled as **reconstruction of a partial present**, not unconstrained forecasting of an unknown future. Before a percept arrives, long-term stationary statistics supply the prior so that bias from the preceding sentence does not contaminate the next one. Any one-step temporal link ($\mathrm{AR}(1)$) must be balanced by an anticausal counterpart and explicitly flagged as a source of prediction. Unobserved forecasts may be scored as surprise against what arrives, but must never stand in for observations or drive choosers or motor outputs directly. In LFGC/TSVF terms, present-event reconstruction imposes weaker karmic/worldline constraints than predictive processing because it is anchored by the arriving $I$ at the current boundary rather than forcing unanchored worldlines across $[t, t+\Delta t]$ (see [SpiritualProblems.md](SpiritualProblems.md#predictive-processing-vs-present-event-reconstruction-under-lfgc)).

**Physical mechanism vs. interpretive commitments (TSVF and LFGC).** Because claims about freedom may be contested, we separate the uncontested physical coupling mechanism from the interpretive step. Under standard TSVF — and orthodox quantum mechanics once a prediction drives a present action — acting on a prediction (choosing what to measure, moving an effector, emitting language, or steering an environment) physically couples to future objects, alters $U(\Sigma_2, \Sigma)$ and the measurement projectors $\{P_n\}$, and triggers decoherence or collapse of the future event; where predictor and object share a coupled or entangled state, constraints enter the joint two-state vector $(\langle\varphi(\Sigma_2)|, |\psi(\Sigma_1)\rangle)$ under the ABL rule, whereas strictly separable systems preserve parameter independence ($P(a \mid x, y) = P(a \mid x)$). Standard TSVF alone, however, can be read as block-universe determinism or purely stochastic collapse. **LFGC adds the two interpretive commitments that make the "against PP" thesis specifically about freedom and karma:**

1. **Intermediate underdetermination is real local freedom** (not fixed determinism or primitive randomness), so narrowing the ABL-admissible support on coupled worldlines genuinely reduces freedom.
2. **Measurement settings and attentional stances are efficacious boundary data on $\Sigma_2$**, so holding a narrow, acted-upon predictive stance is not passive bookkeeping — it actively tightens the constraint domain of the coupled worldlines.

**Bidirectional edge mass.** From the column connection budget in [§3.3.3.1](#normalization-and-regularization),

$$
\sum_{i\in\text{est}} |W_{ij}| + \sum_{i\in\text{cand}} |W_{ij}| + u_j = 1,
\qquad u_j \ge 0,
$$

the absolute weights leaving source column $j$ together with its unused fraction $u_j$ define a forward conditional distribution $P(\text{present} \mid \text{source})$ with "unknown" as its explicit outcome. Reading the same underlying co-activation map along rows gives the consistent, reversible anticausal distribution $P(\text{source} \mid \text{present})$. Because both directions share one table, they cannot drift apart or amplify a self-perpetuating forecast.

**Role of the bias / reference neuron.** The reversible dividing reference neuron $(g, b_{\text{in}})$ carries the unassigned probability mass and anchors the normalization denominator:

$$
b_{\text{next}} = \max\!\left(10^{-6},\ g + \sum_{j,p} a_j^p u_j\right).
$$

Surprise registers directly as a discrepancy against expected edge mass, partitioning total mass between explained nodes and the unexplained bias channel.

**Habituation vs. learning.** Habituation is a faster temporal adaptation separate from slow structural weight updates, coupled to the long-term edge-mass expectation. Built as an option inside $\Sigma/\Pi$, habituation mildly amplifies novel discrepancies to motivate saccades (`look`) and may be enabled on `OperatorCritic` to probabilistically nudge operator exploration. Habituation is **disabled on sensory and motor interfaces** so raw sensory evidence and legitimately repeated motor executions are not distorted.

<a id="sigma-and-pi-layers"></a>

### 3.3 $\Sigma$ and $\Pi$ Layers, Normalization, and SVD Inverses

A symbol is a conjunction over concepts in its source order; forming a symbol preserves order, and gathering the resulting symbols into a kind raises order. We index each higher-order pair by its destination concept order $k$, so $\Pi_k$ reads $\mathcal{C}_{k-1}$ and $\Sigma_k$ produces $\mathcal{C}_k$. For a signed linear map, write $W = W^+ - W^-$ with $W^+ = \max(W, 0)$ and $W^- = \max(-W, 0)$. Positive edges preserve polarity and negative edges exchange the poles.

#### 3.3.1 $\Sigma$ (disjunctive synthesis of kinds)

$$
y_i^+ = \sum_{j} \big(W^+_{ij} x^+_j + W^-_{ij} x^-_j\big),
\qquad
y_i^- = \sum_{j} \big(W^+_{ij} x^-_j + W^-_{ij} x^+_j\big).
$$

$\Sigma$ gathers alternative instances into a general kind, staying active when any supporting input is present.

#### 3.3.2 $\Pi$ (conjunctive composition of things)

For an established symbol let $R_i$ contain its connected inputs with strictly positive exponents $w_{ij}$. For either pole $p$ and positive connected inputs,

$$
y_i^p = \prod_{j\in R_i}(x_j^p)^{w_{ij}}
      = \exp\!\left(\sum_{j\in R_i} w_{ij}\log x_j^p\right).
$$

Every connected factor of an established row is required, including a fractional exponent. A zero factor makes that pole zero; an empty row produces zero; padding contributes the multiplicative identity. Wide candidates retain weak exploratory edges using a finite logarithmic floor, require at least one present connected factor, and suppress a product if any mandatory factor ($w_{ij} \ge 1$) is absent.

<a id="6-normalization-and-regularization"></a>

<a id="normalization-and-regularization"></a>

#### 3.3.3 Normalization and Regularization

##### 3.3.3.1 Connection budgets

For a column-budgeted map, established connections have first claim on the outgoing mass of source $j$, candidates share the remainder, and the unused fraction $u_j$ carries no evidence:

$$
\sum_{i\in\text{est}} |W_{ij}|+\sum_{i\in\text{cand}}|W_{ij}|+u_j=1,
\qquad u_j\geq0.
$$

An established sparse row has **at most eight** connected inputs. Candidates have a wider search domain until admission. At a learning break, `SparseGraph.narrow_pool` ranks absolute edge weights and estimates the background noise floor outside the first eight using the universal Donoho–Johnstone `tail_rms` threshold ($1.25\sqrt{2\ln N}\cdot\mathrm{rms}_{\text{tail}}$), preventing unstructured Gaussian initialization noise from exhausting promoted seats. Promoted receptive-field seats are allocated in pages of eight controlled by `architecture.promotionPages` (default `8`, unlocked one page at a time via `promotion_room`). A retained edge must exceed the noise floor plus `candidate_shrink` times the peak. Admission requires the same nonempty sorted support on two consecutive active observations; paired $\Sigma/\Pi$ rows graduate together and publish at the break. An admitted order-zero row contributes its weighted native form to the codebook.

With `architecture.requireWhatWhere` at its default of `false`, order-zero $\Sigma$ can promote a content invariant, a place, or a bound event. When `true`, admission reserves the strongest above-threshold native content edge and place edge, then fills the remaining six slots by magnitude.

##### 3.3.3.2 Reversible dividing neuron

Each competition spans active rows and both poles for one observation. Let $y_i^p$ denote the nonnegative response before competition. At a percept or symbol boundary, set $m_i^p = y_i^p$. At a concept boundary, masked softmax uses $m_i^p = \exp(y_i^p)$ for $y_i^p > 0$ and zero for silent entries. For an incoming reference mass $b_{\text{in}} > 0$,

$$
d=b_{\text{in}}+\sum_{i,p}m_i^p,\qquad
a_i^p=\frac{m_i^p}{d},\qquad
g=\frac{b_{\text{in}}}{d},\qquad
g+\sum_{i,p}a_i^p=1.
$$

The reference neuron participates in the denominator without voting for a concept. Its output $g$ and input $b_{\text{in}}$ travel together as the paired divisive state $(g, b_{\text{in}})$. On descent, restore $m_i^p = b_{\text{in}} a_i^p / g$ (taking logarithms for active concepts; silent entries remain zero). The first reference is one; with inherited unexplained mass enabled, $b_{\text{next}} = \max(10^{-6},\, g + \sum_{j,p} a_j^p u_j)$.

<a id="multiplicative-product-to-unity-and-saturation-bounds"></a>

##### 3.3.3.3 Multiplicative product-to-unity and saturation bounds

Two distinct exponent limits apply to $\Pi$:
- **Dense `SigmaPi4Layer`:** Each product row obeys $\sum_j |w_{ij}| \le 1$ (a bounded geometric mean).
- **Conceptual graph `SparseGraph`:** Each *source* column obeys $\sum_i |w_{ij}| + u_j = 1$, matching $\Sigma$ (a product row's own exponents may sum to more than $1$).

**Decoupled dual normalization (`Σ` additive vs. `Π` multiplicative).** Both reference outputs ($g_\Sigma, g_\Pi$) remain **decoupled** from the weight-matrix bias column (`_bias_column`), traveling strictly between normalization boundaries. On $\Pi$, exact product-to-unity is implemented behind the opt-in flag `architecture.piProductNormalization` (default `false`) via `MultiplyingNeuron` / `ProductState` in [`SigmaPiOperator.py`](../bin/SigmaPiOperator.py), restricting the product to the sparse active support $A$ selected by the parameter-free universal Donoho–Johnstone `tail_rms` floor ($1.25\sqrt{2\ln N}\cdot\mathrm{rms}_{\text{tail}}$, matching `SparseGraph.narrow_pool` with exact $y > 0$ fallback when $N \le K$, avoiding arbitrary constants like `0.01`):

| | **$\Sigma$ (Additive, identity $= 0$)** | **$\Pi$ (Multiplicative, identity $= 1$)** |
| --- | --- | --- |
| **Incoming bias** | $b_\Sigma \in (0, 1]$ | $B_\Pi \in [1, e]$ ($\log B_\Pi \in (0, 1]$) |
| **Denominator** | $d_\Sigma = b_\Sigma + \sum_{A} m_i^p$ | $d_\Pi = \log B_\Pi + \sum_{A} (-\log y_i^p)$ |
| **Normalized output** | $a_i^p = m_i^p / d_\Sigma \in (0, 1)$ | $a_i^p = (y_i^p)^{1/d_\Pi} \in (0, 1]$ |
| **Bias output** | $g_\Sigma = b_\Sigma / d_\Sigma \in (0, 1]$ | $g_\Pi = \exp(1 - \log B_\Pi / d_\Pi) \in [1, e]$ |
| **Conservation law** | $g_\Sigma + \sum_{A} a_i^p = 1$ | $g_\Pi \cdot \prod_{A} a_i^p = 1$ |
| **Exact inverse** | $m_i^p = (b_\Sigma / g_\Sigma)\, a_i^p$ | $y_i^p = (a_i^p)^{d_\Pi},\; d_\Pi = \log B_\Pi / (1 - \log g_\Pi)$ |
| **Next-layer bias ($u_j$)** | $b_{\Sigma,\text{next}} = g_\Sigma + \sum_{A} a_j^p u_j$ | $\log B_{\Pi,\text{next}} = (1 - \log g_\Pi) + \sum_{A} u_j (-\log a_j^p)$ |

- **Additive identity (`0`) on weights and exponents:** On $\Sigma$ weights and $\Pi$ exponents, `0` means disconnected ($x^0 = 1$).
- **Multiplicative identity (`1`) on $\Pi$ factors, continuous `[0, 1]` activations:** Each $\Pi$ input and output lives continuously in $[0, 1]$ so inactive seats fade smoothly to `0`, while `MultiplyingNeuron` excludes zeros/noise via `rms_support_mask` so $g_\Pi \in [1, e]$ stays strictly bounded and reversible.
- **Exact $u_j$ conservation:** When $u_j = 1$ after a `ProductState`, $\log B_{\Pi,\text{next}} = 1 \implies B_{\Pi,\text{next}} = e$ identically, mirroring $b_{\Sigma,\text{next}} = 1$ in $\Sigma$.

#### 3.3.4 SVD Weights

For a retained singular frame of a linear map, the reverse uses the thresholded pseudoinverse $W^\dagger$:

$$
W=U\operatorname{diag}(s)V^\top,\qquad
W^\dagger=V\operatorname{diag}(s^\dagger)U^\top,
\qquad
s_i^\dagger=\begin{cases}
1/s_i & s_i>\max(2^{-12}\max_j s_j,2^{-20}),\\
0 & \text{otherwise}.
\end{cases}
$$

Reverse coefficients split into polarity-preserving and polarity-exchanging parts just as in §3.3.1. For known delayed inputs $x_H$, subtract their forward contribution and invert the free columns, $\hat x_F = W_F^\dagger(y - W_H x_H)$. Under local learning, updates to persistent factors and admissible sparse support are published at the brick boundary.

---

## 4. System 2: Attention, Control Learning, and Language

### 4.1 Summit Attention and the Cognitive Round

Summit reads one graph-only **Attention Cortex** (`Cortex`) through **`SummitHeads`** (`network.downward`), a **1-stage divisive-gain** network emitting $H$ = `architecture.attentionHeads` undivided `(idea, order)` points per round with zero-initialized `sigma.bias`. When reading `Cortex.width`, narrow output patches interleave slices of `Cortex.learned` alongside full-field context so every head sees a cross-section of learned graph responses without direct focus side-wires or internal `.where` slicing. On labeled close turns, `answer_target` credits only the closest whole head, leaving simultaneous requests intact.

1. **Attention.** Each head projects its own opaque request; their per-pole maximum guides the next encounter.
2. **Grammar.** `OperatorCritic` favors lower predicted cost among legal operations. In the Summit path, acquisition is implicit and motor illumination is independent of the discrete choice (retaining `look` and `act` positions for compatibility).
3. **Motor intent.** An attention point descends as an undivided concept through [general graph descent](../bin/GraphPump.py) (`Salience.imagine`). Only order-zero illumination landing on [`MotorCortex`](../bin/MotorCortex.py) ($x < 0$) commits a stroke.

<a id="cognitive-round-summary"></a>

A fresh sentence starts with an open look ($O = (1, 1)$, $\alpha_{\text{mind}} = 0$) so initial perception is never over-constrained. Admission builds the occurrence index and opening field.

| Stage | Read or write | Operation |
| --- | --- | --- |
| 1. Ascent | Sensory Cortex, Motor Cortex and proprioception → graph | Combine sensation ($x > 0$) with the prior sensory request, join powered motor slots ($x < 0$) via shared dorsal `.where` plus proprioception, and lift the encounter through $\Pi$ and $\Sigma$ into Attention Cortex. |
| 2. Summit | Attention Cortex and memory → commands | Select $H$ undivided `(idea, order)` points and a legal grammar operation from graph-only Attention Cortex. Update the paired temporal state for active lanes. |
| 3. Descent | SymbolSpace → ConceptualSpace → Sensory & Motor Cortices | Unroll one resident clause in SymbolSpace and reverse $\Sigma/\Pi$ once in general descent to illuminate Sensory Cortex ($x > 0$) and Motor Cortex ($x < 0$), demuxing only at the bottom sensorimotor boundary. |
| 4. Motor commit | Motor Cortex → OutputSpace | Accumulate illuminated $x < 0$ pre-stamped motor slots by power-weighted average; at sentence close decode onto `basic_percepts` via cosine (norm-invariant) `.what`-only matching. |
| 5. Feedback | Motor Cortex & round record → next Ascent | Written Motor Cortex columns persist into the next Ascent until lane reset; Proprioception carries operator, progress, clock, and 16 latches. Seal completed outputs and reset only lanes that roll over. |

The sensory request from round $t$ meets the observation at $t+1$ (also under the `twoWayPump` schedule). Written Motor Cortex columns and internal proprioception reach the next Ascent.

**MTM as temporary tree structure (experimental).** A lane can attach its active MTM identity chains to the conceptual graph for one round. Each chain is a shared parent with weighted participant edges, evaluated in parallel before Attention Cortex selects surprise/canopy winners and reversed along named requests during Descent while preserving one Ascent, one Summit choice, and one Descent.

A **brick** groups rounds under one published weight version. Each lane has its own sentence cursor; closing a sentence ends its credit segment, and durable changes publish at the brick boundary. Sleep is separate from the round.

### 4.2 Local Control Learning

#### 4.2.1 Online `TD(0)` and Q Learning

`OperatorCritic` learns **online via `TD(0)`** (`noBackprop=true`, $K = 8$ sparse `Ports`, brick-frozen composed control inverses) with **no episode `CostTape`**: only the current pending decision and its emphasis issuer are retained per sentence and lane, and unsettled LTM `store()` birth witnesses live in `BirthRows` (freed on recall or Sleep). For a horizon $H$, step bound $c_{\max}$, terminal bound $C_{\max} > 0$, and positive step budget, define

$$
B=\min(Hc_{\max},C_{\max}),\qquad
G_t=\frac{C_T+\frac{B}{Hc_{\max}}\sum_{r=t}^{T}c_r}
{1.25(B+C_{\max})}.
$$

Costs are bounded before accumulation and returns lie in $[0, 0.8]$. Returns stop at sentence boundaries; a continuing episode cut by a page boundary bootstraps from its least costly legal successor.

<a id="dual-chooser-credit-cost-to-go-and-cost-inversion"></a>

#### 4.2.2 Dual chooser credit: cost-to-go and cost inversion

1. **Discrete operator choice (cost-to-go fitting).** Menu actions have no continuous derivative between operators. Fitting `OperatorCritic` to step cost plus the cheapest legal successor estimate (or terminal score at close) updates each operator's $\Sigma/\Pi$ weights locally from `desired - z` (no backprop).
2. **Continuous downward control (cost-minimizing inversion).** Inverting `OperatorCritic` toward lower cost (`input_role='control'`, target shift $-Q(s_t, a_t)_+$ through brick-frozen `cost_pi_inverse`) produces a dense directional field correction $\Delta x_t$ for the issuing head across the lag-1 pump delay.
3. **Why both halves work together.** Fitting cost-to-go underneath the one-step cost inverse makes the continuous control error farsighted across the full sentence horizon.
4. **Boundary with perceptual learning.** Within-tick perceptual, conceptual, and composition layers propagate error directly through their inverses with **no tape**. Independent local targets per Summit head preserve operator add/drop invariance.

#### 4.2.3 Stationary Closed-Loop `SummitRehearsal`

Local answer credit for `SummitHeads` is reinforced by **`SummitRehearsal`** ([`LocalLearning.py`](../bin/LocalLearning.py)) under stationary replay, with **no labels entering the pump**. Each rehearsal pass collects `(hidden, goal, known, speak)` samples at labeled turns, computes `answer_target` from `sigma.project(hidden)`, and settles `stages[0].sigma` once via `LocalTrainingStep`. Stationary passes iterate to a closed-loop fixed point, publishing once per pass and clearing pass-1 samples so transient early projections do not bias convergence. Consolidation runs **before** `SummitRehearsal` so `save_weights` does not invalidate settled readouts.

### 4.3 Language and Parallel WFF Evaluation

Grammar builds expressions from the concepts Attention selects. `SymbolSpace.reverse` unrolls an atom in one position or a binary clause in two ordered positions with a validity mask. For a nested relation `R1(S0, R2(S1, S2))`, the first descent emits the local terminal and leaves a link; Summit activates the linked slot before the next descent emits its two terminals. Fixed forward scans retain compact provenance even with `roundReverseRules=true`.

With parallel expression evaluation, constructing a well-formed formula (WFF) and evaluating it are distinct operations. Parsing attaches syntax including binding nodes; explicit `understand(node)` caches an idea without replacing lexical, grammatical, or binding information, and an enclosing expression reuses it only when no external binder can change its interpretation. Only a completed, resolved root can be published as a sentence idea.

---

## 5. Development, Consolidation, and Affective Transfer

### 5.1 Age-Gated Offline Sleep Consolidation

Offline sleep consolidation in [`Sleep.py`](../bin/Sleep.py) is developmentally gated at `CONSOLIDATION_MIN_AGE = 1.0`. Below age `1.0` — mirroring the delayed maturation of medial entorhinal grid cells and multi-step sharp-wave ripple replay — learning remains strictly online and behavioral (no one-shot trust-weighted sleep consolidation), while LTM forgetting remains active at all ages. At `age >= 1.0`, offline consolidation activates alongside continuing forgetting.

### 5.2 Developmental Curriculum and Macro-Arc

The authoritative curriculum specification lives in [LessonPlan.md](LessonPlan.md) (implemented by `age-chart.json`, `operator-ages.json`, `SyntheticMath.py`, `Teacher.py`, and `Assessment.py`):

- **Pre-age-2 text is a non-grammatical sign.** Before age `2.0`, every task uses an operant stimulus–response game with disjoint stimulus casts across games and at most one newly introduced operator per stage.
- **Anti-cheat generation.** Algorithmic generators, held-out spatial regions/shifts, balanced targets, and per-class accuracy floors block zeroth-order constant-output shortcuts.
- **Four-phase macro-arc:**
  1. **System 1 (`0.00–1.46`)** — `AnimusConditioning` (`0.00`), pre-consolidation single-operator games (`0.54–0.98`), and post-consolidation flat-field logic (`1.00–1.46`).
  2. **Symbolic Transition & System 2 (`1.50–4.50`)** — grounding (`interpret`, `symbolize`, `define`), compositional grammar, mereology, arithmetic, `intuit`, and `infer` (`Statement / Question / Answer` from `2.00`).
  3. **Unsupervised World-Model Perfection (`4.50–22.00`)** — self-supervised prediction error and luminosity replace dense external labels; Piagetian (`6.0–12.0`), quantitative, and formal exams (`13.0–22.0`) certify maturity.
  4. **Affective Deconditioning (`~12.0–18.0+`, anchored at `14.5`) & Mahamudra (`> 22.00`)** — extinguish reactive valence bias on attention/recall, then relax top-down accuracy-forcing so open luminosity leads in uncollapsed isomorphism.

### 5.3 Affective Transfer

To solve multi-step delayed stimulus–response chains (such as second-order classical conditioning and `store → recall`) without distorting truth with artificial rewards, [Affective Transfer](plans/2027-01-01-affective-transfer.md) introduces a **proprioceptive UCS channel** (`Proprioception.ucs_seats() == slice(222, 224)` inside `SEATS = 256`, pleasure then pain) paired with `LongTermMemory.episodic_ucs` (`[capacity, 3]`) and signed `ViterbiCredit` cost — keeping **concepts strictly valence-free**:

- **Orthogonality invariant:** `v(x) < 0` denotes benefit/relief and `v(x) > 0` denotes aversion/effort. It never modifies perceptual codes, sparse graph weights, truth poles, luminosity, or `LTM0.trust`.
- **Local TD(0) backup:** Whenever $A$ precedes or predicts $B$, $v(A) \leftarrow \operatorname{clamp}_{[-1,1]}((1-\eta)v(A) + \eta(c_{\text{imm}}(A \to B) + \gamma v(B)))$, decaying naturally under extinction.
- **Intrinsic epistemic relief:** Even with zero external reward, $c_{\text{intrinsic}, t} = c_{\text{effort}, t} + \alpha_E (E_t - E_{t-1}) - \alpha_L (L_t - L_{t-1})$ assigns negative cost to error reduction and luminosity gain.
- **Closing `store → recall`:** Recalling a beneficial memory $m$ injects $\gamma v(m)$ immediately into the local TD target, propagating backward to the earlier `store` step.

---

## 6. Conclusion

BasicModel specifies an end-to-end cognitive architecture built around a single structural commitment: **keep world-highlight ($I$) and attention-highlight ($O$) distinct**. Across four-valued truth and luminosity, rational dependent co-origination, reversible dividing normalization, unified sensorimotor ascent and descent, local `TD(0)` control with stationary `SummitRehearsal`, and a developmentally gated curriculum, every mechanism serves both computational tractability and ethical safety — producing a mind that inspects its own grounds, contracts rather than hallucinates under mutual coupling, and preserves an unanalyzed space for coexistence.

---

## Appendix A: Spaces of the Basic Model

![PerceptualSpace, with its Sensory and Motor Cortices, grounds ConceptualSpace, SymbolSpace and Summit. Ascent and descent share one graph.](diagrams/vector_spaces.svg)

## Appendix B: Ramified Orders of Concepts

![Individuals have order zero. A determiner lowers a kind by one order. Judgments are unordered.](diagrams/orders_ladder.svg)

## Appendix C: Single-Pump Cognitive Round

![Ascent, Summit intent, single descent, stroke commit and persistent feedback](diagrams/single_pump_round.svg)
