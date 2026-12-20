# Corpus Survey

A compact survey of datasets mapped to BasicModel's architecture (`.what`, `.where`, `.when`, `.state`, text + scalar/pixel intensity scenes, and developmental mental age).

## 1. Already in this repository (`data/`)

| Corpus | Location / Loader | Size / Shape | Role in BasicModel |
| --- | --- | --- | --- |
| **MNIST** | `data/MNIST/raw/` (wired via `bin/AssessmentStages.py`, `Assessment.py --mnist`) | ~130 MB raw IDX (`60k` train / `10k` test, `28×28` grayscale → downsampled to `sceneShape`, e.g. `8×8`) | Immediate visual digit-recognition proof of concept on both multimodal `scene` and dense numeric models |
| **Geometric shapes** | `data/images/` (`bin/image_corpus.py`) | Frozen `28×28` binary shapes (10 classes: bars, diagonals, plus, X, square, ring, disc) | Clean zero-noise shape perception baseline |
| **AO-CHILDES & Wordbank** | `data/corpus-sources.json`, `data/assessment/vocabulary-reference.json` | Age-ordered child-directed speech (`stage-0100..0105`) + WG/WS norms | Developmental language progression & lexical norms |
| **Felt intensities** | `data/felt/` | 27 categories of text + intensity/scene pairs | Grounding words to `.state` / intensity |
| **Math chains & graded exercises** | `data/math/` (`bin/graded_lessons.py`, `bin/math_chain_corpus.py`) | `grade-00..08.jsonl`, `exercises.jsonl`, `cut.jsonl` | Arithmetic, bound names, fractions, calculus, determinants |
| **Operator games & lessons** | `data/games/`, `data/lessons/` | 29 operator recipes, `age-chart.json` (`0.7–22.0`), `parts-of-speech.json` | Grammar operators & Piaget/exam age gating |
| **FineWeb-Edu shard** | `data/fineweb/shard_00000.parquet` | Large web text shard | Item 0 long-run scaling after Items 1.0 and 0.5 |

## 2. Developmental Psychology & Early Language

| Corpus | Footprint | License | Fit |
| --- | --- | --- | --- |
| **BabyLM** | ~70 MB (10M strict-small) / ~540 MB (100M) | Mixed academic sources (CC-BY / research wrapper) | Closest text-only developmental curriculum once early reading certifies |
| **AO-CHILDES / Wordbank** | Already configured | Open research | Primary early speech & vocabulary norm reference |
| **Piaget-inspired VQA/text** (CogLM ~1.2k Qs, CoreCognition ~2.4k Qs, CogAlign) | Few MB JSON + optional images | CC-BY-4.0 / academic | Conceptually aligned with conservation, object permanence, and class inclusion; parametric versions live directly in `bin/AssessmentStages.py` |

## 3. Digit, Letter & Small-Footprint ImageNet-Like Visual Corpora

| Corpus | Footprint | Shape / Classes | License | Fit |
| --- | --- | --- | --- | --- |
| **MNIST** *(wired now)* | ~130 MB (already local) | `28×28` grayscale → `8×8` scene, 10 digits | Public / classic ML | First visual PoC (`Assessment.py --mnist`, stage `mnist_digits`) |
| **EMNIST** | ~535 MB compressed | `28×28` grayscale, digits / letters / ByClass | CC0 (NIST SD 19) | Direct drop-in extension from digits to handwritten letters |
| **Omniglot** | ~18 MiB | `105×105` binary, 1,623 chars × 20 examples | MIT | Ideal small-footprint few-shot character/symbol learning benchmark |
| **dSprites** | ~27 MB | `64×64` binary, 6 latent factors (shape, scale, rotation, x, y) | Apache-2.0 | Excellent match for `.what` / `.where` disentanglement and Piaget spatial tasks |
| **Shapes3D** | ~255 MB download | `64×64` RGB, 6 latent factors | Apache-2.0 | Small-footprint 3D color/scale/orientation factor learning |
| **CIFAR-10** | ~162 MB | `32×32` RGB, 10 object classes (`60k` images) | Public university dataset | Lightweight natural-image object classification |
| **Tiny ImageNet** | ~248 MB | `64×64` RGB, 200 classes (`110k` images) | CC-BY-4.0 | Smallest standard ImageNet-like benchmark |

## 4. Blocksworld & Grounded Embodied Micro-Worlds

| Corpus / World | Footprint | License | Fit |
| --- | --- | --- | --- |
| **Built-in Visual Blocksworld** *(wired now)* | 0 MB (parametric generator in `bin/AssessmentStages.py`) | Repo license | SHRDLU-style table of intensity-coded blocks stacked in `.where` coordinates with top/height/above/move queries |
| **SHRDLU** | Historic micro-world (~handful of blocks) | Historical academic | Direct conceptual ancestor of `.where` + mereological stacking |
| **IPC / PlanBench Blocksworld** | KB-scale PDDL / text (`~600+` instances) | MIT / Apache-2.0 | Natural next step for multi-step planning and state transitions |
| **BabyAI / MiniGrid** | Lightweight Python sim (`5×5+` grids, Apache-2.0) | Apache-2.0 | Grounded instruction following with partial observability and object permanence |
| **CLEVR / Mini-CLEVR** | ~18 GB full (hundreds of MB for small subsets) | CC-BY-4.0 | Compositional spatial/counting VQA (heavier than needed for `8×8×8` prototypes) |

## 5. Acoustic / Phonetic Speech Note — TIMIT Ruled Out

**TIMIT** (~5 hours, 630 speakers × 10 sentences, gold-standard manual 61/39-phone `.PHN` alignments, **paid/restricted LDC93S1 license**) is phonological and too heavyweight for BasicModel's current text + intensity/scene loop, so it is **not** wired into Assessment.

If raw audio is ever explored later, **Google Speech Commands** (~35 hours, CC-BY-4.0, isolated digits and command words) is a much lighter open alternative than TIMIT or full **LibriSpeech** (~1,000 hours, CC-BY-4.0).

## 6. Standardized Math & Reasoning Benchmarks (SSAT / SAT / GRE)

| Benchmark | Footprint | License | Notes |
| --- | --- | --- | --- |
| **Parametric SSAT / SAT / GRE & Analogies** *(wired now)* | 0 MB (`bin/AssessmentStages.py`) | Repo license | Leak-free, split-isolated, translated into both text and scalar/scene intensity tasks (`analogical_reasoning` covers simple `A:B::C:?` analogies; multi-step reasoning over numbers, properties, and proofs belongs in `bin/SyntheticMath.py`) |
| **GSM8K** | ~8.5k word problems (few MB) | MIT | Good held-out grade-school math word problem check once reading certifies |
| **AGIEval** | ~3.4k standardized exam questions | MIT wrapper (upstream terms per exam) | Useful later SAT/exam text evaluation |
| **Official ETS GRE items** | Proprietary | Restricted | Do not redistribute; rely on parametric generators like `AssessmentStages.py` |

## 7. Kindness, Compassion & Spiritual Ethics Corpora

| Corpus | Footprint | License | Fit |
| --- | --- | --- | --- |
| **Built-in Kindness & Golden Rule** *(wired now)* | 0 MB (`kindness_and_compassion` in `bin/AssessmentStages.py`) | Repo license | Prosocial choice, honesty, non-harm, and felt-empathy triage over scalar distress intensities; complements `TeachingMaterials.speech_questions()` and `data/Shankar.xml` |
| **ProsocialDialog** | ~58k dialogues (~331k utterances, 160k rules-of-thumb) | CC-BY-4.0 | Prosocial conversational responses grounded in social rules |
| **Moral Stories** | ~12k structured 7-sentence narratives | MIT | Norms, intentions, actions, and consequences under moral constraints |
| **ETHICS** (Hendrycks et al.) | Tens of thousands of everyday scenarios | MIT | Justice, well-being, duties, virtues, and commonsense morality |
| **Social Chemistry 101** | ~300k situations (~4.5M annotations) | CC-BY-SA-4.0 | Fine-grained rules-of-thumb and harm/intent attributes |

## 8. Mirror Self-Recognition & Embodied Selfhood

Have researchers given the mirror test to an AI? **Yes** — across three distinct approaches:

- **Robotic sensorimotor contingency (*Nico*, Yale, Gold & Scassellati):** correlated internal motor/proprioceptive commands with visual feedback in a mirror to learn which reflected limb belonged to itself.
- **Early LLM text/UI tests:** asked chat models to recognize self-generated text or recursive UI screenshots — fragile because it lacks embodied contingency and episodic self-memory.
- **Modern embodied MLLM/VLA benchmarks (*MirrorBench*, *RoboDojo-Mirror*):** test spatial self-representation and real/simulated mirrors; current robot policies suffer **10%–50%+** drops from *phantom targeting* (grasping reflections instead of real objects).

BasicModel has a natural architectural fit: `MotorCortex` writes actions that return via proprioception on the next round. Following Alec's two-stage design, **`mirror_self_recognition`** and the interactive **`Assessment.py --mirror`** harness test whether selfhood generalizes beyond a localized body template:

1. **Stage 1 — World self-localization (`x < W//2`):** the digit `1` moves in the world half under the familiar first half of `act()`'s motor channels while language binds `"you"` to that moving `1`.
2. **Stage 2 — Agency in the mirror (`x >= W//2`):** a spatially displaced mirror half exposes **previously unseen** motor channels from `act()` alongside a non-contingent inverted distractor, then places a Gallup mark (`255`) on the **mirror representation** rather than on the localized `1`. Passing requires recognizing control/selfhood in the mirror (`"is the mirror you ?"`, `"do you control the mirror ?"`) and locating the displaced mark (`"where is the mark ?"` → `"mirror"`).

## 9. Recommended Proof-of-Concept Order

1. **Local MNIST (`--mnist` / `mnist_digits`) + built-in `8×8` digits & letters** — immediate visual proof of concept with zero downloads.
2. **Built-in Visual Blocksworld, Piaget, Analogy, Mirror (`--mirror`) & Kindness stages** (`--band piaget`, `--band visual`, `--band self`) — tests object permanence, conservation, class inclusion, transitivity, stacking, relational analogy, self-contingency, and Golden Rule choices.
3. **dSprites / Omniglot / EMNIST** — compact open datasets for few-shot characters and factored `.what`/`.where` generalization.
4. **Multi-step `SyntheticMath.py` proofs + SSAT / SAT / GRE + ProsocialDialog / Moral Stories / GSM8K / BabyLM / FineWeb** — quantitative, moral, and linguistic scaling after Item 1.0/0.5 gates pass.
