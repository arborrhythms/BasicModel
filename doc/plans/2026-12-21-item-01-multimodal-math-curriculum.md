# Item 0.1 — 12-Hour Multimodal Synthetic-Math Curriculum (`200 words/s`)

Status: Approved specification (Alec, 2026-12-21). Execute once Items **1.0** and **0.5** meet the prerequisites below.

## Goal

Train a fresh `BasicModel` via [Teacher.py](../../bin/Teacher.py) and [AssessmentStages.py](../../bin/AssessmentStages.py) for **12 hours at ~200 words/s** (~8.64M gross words; ~7.3M net training words after ~15% validation, consolidation, and checkpoint overhead) on a **multimodal synthetic mathematical curriculum** targeting **college-level mental age (`18.0–22.0`)**.

## Locked Design Decisions (Alec, 2026-12-21)

1. **Strict mastery gating (no time-cap skipping):** The student MUST pass each stage's `validation` mastery bar before advancing to the next stage. If the 12-hour run stops before college, that honest developmental frontier is the recorded result.
2. **Corpus mix:** Primarily multimodal synthetic math (`sceneShape = (8, 8, 1)` visual intensity grid + `[0, 1]` felt intensity scalar + `act()` motor/proprioception + text) paired with developmental language, kindness/compassion, and **basic QA over a known bounded corpus** (short presented reading passages/stories where QA answers are grounded in the known corpus, without expecting open-world English vocabulary outside lived/presented experience).
3. **Training stack:** Pure local learning (`noBackprop=true`, `sigmaPiCostCritic=true`, `NormalizePercepts=true`, `normalizationUnexplainedMass=true`), packed `B=48` `mlx-native` bricks, and a single `sceneShape = (8, 8, 1)` sensory manifold from Hour 0.

## Budget and Checkpoint Cadence

- **Gross budget:** `12 h × 3,600 s × 200 words/s = 8.64M words`.
- **Net training budget (~85%):** **~7.3M training words** packed into `B=48` bricks (`8–10` words per lesson on average).
- **Spiral review ratio:** Each active stage mixes **80% active stage examples + 20% spiral review** drawn from already-mastered stages so reading, naming, and earlier operations do not regress.
- **Periodic checkpoints (~15%):** Every **30 minutes** (~300k words), evaluate the `validation` split on the active and review bands, run a bounded consolidation sweep, and write a resumable checkpoint.
- **Immutable held-out exams:** Never read `test` splits for gating or curriculum selection. Run full held-out `test` assessment ([age-chart.json](../../data/lessons/age-chart.json) `44` rows + `31` [AssessmentStages.py](../../bin/AssessmentStages.py) stages + `--mnist` + `--mirror`) at Hours **4**, **8**, and **12** (or end-of-run), recording the exact achieved mental age and frontier.

## Multimodal Physical Grounding Map

Every developmental tier pairs verbal prompts with the shared `8×8×1` intensity cortex, `[0, 1]` felt scalar, and `act()` motor/proprioception loop:

| Age Tier | Physical Experience & Non-Verbal Channels | Verbal / Symbolic Pairing |
| --- | --- | --- |
| `0.7–2.0` | Lit-dot counts on `8×8×1`, scalar brightness `25a/255`, drawn marks `[***]`, occluded empty frames, Stage-1 embodied digit `1` moved by familiar `act()` motor channels | `one word`, `recognise a form`, `echo`, `Felix`, `number names`, `feelings`, `spoken instructions`, `collections`; zero-shot **Mirror Stage 2** (unseen motor channels) held out strictly for assessment |
| `2.0–5.0` | Local `data/MNIST/raw` (`8×8`), synthetic shifted/shaded `0–9` digits & `A–Z` letters, subitizing dot grids | `sentences`, `clause_examples`, `bound names`, `successor`, basic QA over the known bounded story corpus, `reading_two`/`reading_four` |
| `5.0–9.0` | Tight-vs-spread & poured-luminance conservation scenes, `blocksworld` stacks/moves, `2×2` attribute matrices, left-right perspective flips, coin balances with felt worry scalar | `addition` (4 modalities), `subtraction`, `balances`, `chains` (2–3 step + distractors), `logic` (`and`/`or`/`xor`), Piaget concrete stages |
| `9.0–12.0` | `a × b` tiled rectangles for products, area conservation, and `p/q` fractions | `products`, `fractions`, `SyntheticMath.py` **`number properties`** (parity, primes, GCD/LCM, modular arithmetic), `analogical_reasoning`, `proportional_reasoning`, `combinatorial_reasoning` |
| `12.0–14.5` | Balance-beam torque scenes, multi-step scene/word chains, felt empathy scalar paired with prosocial choices | `linear equations`, `SyntheticMath.py` **`multi-step reasoning`**, SSAT stages (`ssat_arithmetic_and_percent`, `ssat_pre_algebra_and_geometry`), `kindness_and_compassion` |
| `14.5–18.0` | Plotted coordinate points/segments on `8×8×1` (slopes, right-triangle legs), colored-dot arrays for probability/growth | `right triangles`, `quadratic equations`, all 4 `sat_*` stages (`sat_heart_of_algebra`, `sat_problem_solving_and_data`, `sat_passport_to_advanced_math`, `sat_geometry_and_trig`) |
| `18.0–22.0` | Finite-difference motion frames on `8×8×1` (`f(t+1)-f(t)`), Riemann tile sums, `2×2` grid transforms (determinant/area scaling), Venn-overlap scenes | `SyntheticMath.py` **`simple proofs`** (identities, parity/divisibility, syllogisms), all 4 `gre_*` stages (`gre_quantitative_comparison`, `gre_discrete_probability_and_combinatorics`, `gre_calculus_and_linear_algebra`, `gre_number_theory_and_logic`) |

## Strict Mastery-Gated 8-Phase Curriculum

Stages advance strictly in order; promotion requires passing **every** listed `validation` gate (with no time-cap bypass). Each phase trains on `80%` active stage + `20%` spiral review of mastered phases.

| Phase | Target Age | Active Content (`train` splits) | Required `validation` Promotion Gate |
| --- | --- | --- | --- |
| **0. Foundations & Reading** | `0.7 → 2.0` | Early lessons (`one word`, `recognise a form`), word boundaries, `echo`, `first_ten` (`Felix`); [SyntheticMath.py](../../bin/SyntheticMath.py) `number names`, `feelings`, `spoken instructions`, `collections`; `object_permanence`, `magnitude_discrimination`, `invisible_displacement`, Stage-1 embodied `1` control | `age ≥ 1.75`, `echo ≥ 18/19`, `Felix ≥ 10/11`, sensorimotor stages ≥ `85%` (record held-out Mirror Stage 2) |
| **1. Syntax, Vision & Bounded-Corpus QA** | `2.0 → 5.0` | `sentences` + `clause_examples`, `bound names`, `successor`; [age-chart.json](../../data/lessons/age-chart.json) `2.0–5.0` sentences & counting; basic QA over the known bounded corpus; `mnist_digits`, `digit_recognition`, `letter_recognition`, `subitizing_and_cardinality` | `age ≥ 4.5`, `reading_two`/`reading_four` ≥ `85%`, bounded-corpus QA ≥ `80%`, `mnist_digits`/`digit_recognition` ≥ `80%`, `subitizing` ≥ `85%` |
| **2. Concrete Operations & Physical World** | `5.0 → 9.0` | `addition` (4 modalities), `subtraction`, `balances`, `chains`, `logic`; Piaget concrete stages (`conservation_of_number`, `conservation_of_quantity`, `class_inclusion`, `seriation_and_transitivity`, `reversibility_and_inverses`, `classification_and_matrix`, `spatial_perspective_and_symmetry`), `blocksworld` | `age ≥ 8.5`, `addition` ≥ `85%`, Piaget concrete ≥ `80%`, `blocksworld` ≥ `80%` |
| **3. Multiplicative, Fractions & Analogies** | `9.0 → 12.0` | `products`, `fractions`, `number properties`; `conservation_of_area_and_fractions`, `analogical_reasoning`, `proportional_reasoning`, `combinatorial_reasoning` | `age ≥ 11.5`, multiplicative/analogy/proportion ≥ `80%` |
| **4. Middle School & Kindness (SSAT)** | `12.0 → 14.5` | `linear equations`, `multi-step reasoning`; `ssat_arithmetic_and_percent`, `ssat_pre_algebra_and_geometry`, `kindness_and_compassion` | `age ≥ 14.0`, SSAT ≥ `80%`, `kindness_and_compassion` ≥ `85%` |
| **5. High School Algebra, Data & Geometry (SAT)** | `14.5 → 18.0` | `right triangles`, `quadratic equations`, plotted geometry/probability scenes; all 4 `sat_*` stages | `age ≥ 17.5`, SAT band ≥ `75%` |
| **6. College Foundations & Proofs (GRE)** | `18.0 → 22.0` | `simple proofs`, finite-difference calculus / Riemann / `2×2` transform / Venn scenes; all 4 `gre_*` stages | `age ≥ 20.0–22.0`, GRE band ≥ `75%` |
| **7. Consolidation & Final Graduation Exam** | `All` | Balanced spiral polish + consolidation + full held-out `test` evaluation (`age-chart.json`, 31 `AssessmentStages`, `--mnist`, `--mirror`) | Immutable transcript & final checkpoint |

## Prerequisites Before Launching Item 0.1

- **Item 1.0 (Codex):** `mlx-native` steady `≥ 200 words/s` at `B=48 S=4`, `mlx-brick` Metal parity cleared, local-learning graduation (`noBackprop`, `sigmaPiCostCritic`, `NormalizePercepts`, `normalizationUnexplainedMass`) verified on MPS `bf16` held-out gates (see [Testing.md](../Testing.md)).
- **Item 0.5 (Curriculum & Teacher):**
  - Add `number properties`, `multi-step reasoning`, and `simple proofs` (plus visual instantiations for higher-tier geometry/calculus/matrices) to [SyntheticMath.py](../../bin/SyntheticMath.py).
  - Add Stage-1 embodied mirror & stage training generators to [AssessmentStages.py](../../bin/AssessmentStages.py).
  - Add a **packed `B=48` multimodal brick runner** and **strict mastery-gated spiral scheduler** to [Teacher.py](../../bin/Teacher.py) so synthetic lessons run at native `~200 words/s` throughput instead of unbatched eager calls.
- **Related docs:** [ModelAge](../ModelAge.md), [CorpusSurvey](../CorpusSurvey.md), [Testing](../Testing.md).
