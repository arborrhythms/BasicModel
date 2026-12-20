# Reversible Bias-Neuron Normalization & Inherited Unexplained Mass

Status: **Unit-reference circuit landed** on `main` via `codex/item10-resident-dispatch` (`ca23c7b3b3`); **inherited unexplained-mass propagation implemented opt-in** (`architecture.normalizationUnexplainedMass=false`) pending ArborStudio MPS `bf16` and `age 1.00` graduation.

## 1. Unit-Reference Divisive Normalization (Default On)

Default configuration on `main`:

- `architecture.NormalizePercepts = true`
- `architecture.NormalizeConcepts = true`
- `architecture.normalizationBias = true`

Within each conceptual order, one shared dividing neuron (`SigmaPiOperator.DividingNeuron`) competes with all positive and negative evidence lanes $(i, p)$:

$$d = 1 + \sum_{i, p} x_{i, p}, \qquad y_{i, p} = \frac{x_{i, p}}{d}, \qquad g = \frac{1}{d}, \qquad \sum_{i, p} y_{i, p} + g = 1.$$

Because $g = 1/d$ is carried in the observation (not as a concept ID or learned weight), the map $\mathbb{R}_{\ge 0}^n \leftrightarrow \Delta^n \setminus \{g = 0\}$ is an exact, memoryless bijection on the simplex:

$$x_{i, p} = \frac{y_{i, p}}{g}.$$

Zero inputs land cleanly on $y_{i, p} = 0, g = 1$ with no `0/0` division. Sharing $d$ across both `(For, Against)` lanes preserves polarity and relative evidence ratios while leaving conceptual coordinates and mereological inclusion untouched.

In the exponential conceptual softmax (`SigmaPiOperator.concept_softmax`), the reference enters with logit $0$ (weight $e^0 = 1$):

$$Z = 1 + \sum_{(i, p) \in \text{live}} e^{x_{i, p}}, \qquad y_{i, p} = \frac{e^{x_{i, p}}}{Z}, \qquad g = \frac{1}{Z}, \qquad x_{i, p} = \log\!\left(\frac{y_{i, p}}{g}\right).$$

Silent seats remain strictly $0$ and are excluded from the competition. When normalization is disabled (`enabled=False`), the gain is identically `1.0`.

**Precision:** Denominator and gain are computed in `float32` (or `float64` for `float64` inputs) so `bf16` mantissa loss does not corrupt reversal.

## 2. Inherited Unexplained Activation Mass (`normalizationUnexplainedMass`, Opt-In `false`)

To give the bias neuron a cognitive interpretation as **evidence not yet explained by established concepts** (and available for candidate formation / learning), each layer can replace the fixed unit reference $1$ with a propagated bias mass $b_{\text{next}}$:

$$u_j = \operatorname{clamp}_{[0, 1]}\!\left(1 - \sum_i |W_{ij}|\right), \qquad b_{\text{next}} = \max\!\left(\varepsilon,\; g_{\text{prev}} + \sum_{j, p} a_{j, p} u_j\right), \qquad \varepsilon = 10^{-6}.$$

### Key properties

1. **Exact initialization equivalence.** When the preceding layer is normalized ($\sum_{j, p} a_{j, p} + g_{\text{prev}} = 1$) and outgoing weights are unassigned ($u_j = 1$), $b_{\text{next}} = g_{\text{prev}} + \sum_{j, p} a_{j, p} = 1$ identically — so the layer starts with the exact behavior of unit-bias normalization.
2. **Mastery-driven sharpening.** As established concepts claim outgoing edges ($u_j \to 0$), $b_{\text{next}}$ shrinks smoothly toward $g_{\text{prev}}$, sharpening established responses while keeping unexplained mass explicit.
3. **Overlapping $\Pi$ safety.** For column-simplex $\Sigma$, `op.unknown` gives $u_j \in [0, 1]$ directly. For overlapping $\Pi$ conjunctions where one percept may feed multiple wholes ($\sum_i |W_{ij}| > 1$), `unused_outgoing_mass` clamps $u_j$ to $[0, 1]$ so unexplained mass is never negative.
4. **Small-bias floor.** The floor $\varepsilon = 10^{-6}$ prevents `0/0` in deep, heavily crystallized layers on quiet inputs.
5. **Exact variable-bias reversal (`DivisiveState(gain, bias)`).** Unlike unit bias, $y / g_{\text{out}} = x / b$, so exact reversal requires carrying $b$ alongside $g_{\text{out}} = b / d$:
   - Linear: $d = b + \sum x$, $y = x / d$, $g_{\text{out}} = b / d$, reverse $x = y / (g_{\text{out}} / b) = b y / g_{\text{out}}$.
   - Exponential: reference enters with logit $\log b$, $Z = b + \sum_{\text{live}} e^x$, $g_{\text{out}} = b / Z$, reverse $x = \log(y / (g_{\text{out}} / b))$.

### Zero overhead when disabled

When `architecture.normalizationUnexplainedMass = false` (default), `incoming_bias=None` is passed at every call site, preserving the exact plain-`Tensor` gain path and `ResidentMLX.py` / `NativeScan.py` lowering from `ca23c7b3b3`.

## 3. Interaction with Pushed Branches (2026-12-20)

| Branch | Status | Interaction with this spec |
| --- | --- | --- |
| `codex/item10-resident-dispatch` (`ca23c7b3b3`) | **Merged** on `main` | Already implements `DividingNeuron`, `normalizationBias=true`, `NormalizeConcepts=true`, `PerceptField.gain`, `HeldOrder.gain`, and 3-stage `ResidentMLX`. Our spec builds directly on top of it. |
| `codex/item10-growth` (`93307fee00`) | Open | Only touches `promotionPages` in `Spaces.py`, `SparseGraph.py`, `data/model.xml`, `data/model.xsd`. Non-conflicting conceptually (minor line-level overlap in `Spaces.py` / `SparseGraph.py` / `model.xml`). |
| `codex/item10-learning` (`6c01ed07c6`) | Open | Touches `Memory.py` and Stage 5 tests only. Zero conflict. |
| `codex/item10-packing` (`b0dca739b8`) | Open | Touches ring/frontier/WFF (`StreamBrick.py`, `WffFrontier.py`, `WffKernel.py`, `PumpPrograms.py`, `Assessment.py`). Zero conflict with normalization; minor merge conflict expected in `Assessment.py` vs our earlier `--stages`/`--mnist`/`--mirror` commit. |
| `claude/graph-state-and-biases` (`023b7b9cc0`) | Open | Large 110-file branch removing `fixation_gain`/sidecars and restoring `Sigma4`/`Pi4` offsets. Independent of activation-level `DividingNeuron` (verify `Sigma4`/`Pi4` offsets stay orthogonal when Claude's branch is reviewed/integrated). |

## 4. Graduation Gate

Keep `architecture.normalizationUnexplainedMass=false` until verified on ArborStudio MPS `bf16` (`B=48 S=4`) and fresh `MM_early.xml` `age 1.00`:

1. Fresh `Teacher.py --gate --model data/MM_early.xml --min-age 1.00 --no-backprop --sigma-pi-cost-critic` reload passes (`one word 8/8`, `recognise a form 8/8`, `echo 19/19`).
2. Matched reconstruction loss, `words/s`, `0` steady graphs, `0/0/0` reads/solves/decomps against `normalizationUnexplainedMass=false`.
3. Overlapping-$\Pi$ candidate formation audit and variable-bias lowering into `bin/ResidentMLX.py` / `bin/NativeScan.py` if promoted.

See [Testing](../Testing.md#resident-dispatch-and-divisive-normalization) for the unit-reference CPU baseline (`45.07s` age `1.00`, `3.80 words/s` on `B=2`).

### Initial CPU A/B Diagnostic (2026-12-20, `B=2 S=2`, seed 1, `noBackprop`, `fp32`)

| Mode | Steady `words/s` | Brick 0 / 1 / 2 `input_reconstruction` |
| --- | ---: | --- |
| Unit bias (`normalizationUnexplainedMass=false`) | `4.88` | `0.632524 / 0.692864 / 0.471213` |
| Unexplained mass (`normalizationUnexplainedMass=true`) | `4.85` | `0.632725 / 0.692907 / 0.470934` |
