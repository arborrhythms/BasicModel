# BasicModel

## Basic Model of Cognition

*The basic model of cognition relies on conceptual hyperplanes and perceptual prototypes to synthesize and analyze the input space. It uses a high-dimensional embedding to characterize mental space and integrates symbolic computation. Its three major operations are intersection (analysis: the top-down division of the presented unity into symbolic generalities), union (synthesis: the bottom-up aggregation of atoms into perceptual particulars), and equality (where symbols are elements that map across perceptual and conceptual domains). See [Philosophy](doc/Philosophy.md) for the analytic/synthetic orientation.*

## Documentation

Start with [FormalSpec](doc/FormalSpec.md) for the compact mathematical specification,
[ModelLoop](doc/ModelLoop.md) for the single-pump runtime contract, [Architecture](doc/Architecture.md)
for the full design, [Params](doc/Params.md) for XML knobs, and [Testing](doc/Testing.md) for verification rules.

### Core Specifications & Architecture

| Document | Description |
|---|---|
| [Formal specification](doc/FormalSpec.md) | ~4-page LaTeX spec: dimensions (`.what`, `.where`, `.when`, `.state`), 4-valued truth, Σ/Π, perceptual towers, spaces, and single-pump round |
| [Model loop](doc/ModelLoop.md) | Normative single-pump cognitive round, attention/control policy, and operator inventory |
| [Architecture](doc/Architecture.md) | Pipeline design, layer types, invertible LDU factorisation, whole paths |
| [Runtime architecture](doc/Componentization.md) | Live ownership map, non-modular mechanisms, and componentization sequence |
| [BasicModel](doc/BasicModel.md) | Cognitive science foundations, and [the model's relation to the article and the book](doc/BasicModel.md#relation-to-the-article-and-the-book) |
| [Installation](doc/Installation.md) | Setup, Makefile targets, `train.py` options, environment variables |
| [Params](doc/Params.md) | XML configuration reference and migration notes |
| [Glossary](doc/Glossary.md) | Single-definition glossary mapping model terms to source identifiers |

### Spaces, Memory & Perceptual/Conceptual Structure

| Document | Description |
|---|---|
| [Spaces](doc/Spaces.md) | Runtime spaces: Input, Part/Perceptual, Modal, Conceptual, Whole/Symbolic, Output, and SymbolSpace |
| [STM](doc/STM.md) | Short-term memory: the working set of ideas, serial and parallel sequencing, attention, end-states and their chain into long-term memory |
| [Orders](doc/Orders.md) | Sets, membership and the ladders of concept order |
| [Mereology](doc/Mereology.md) | Parthood as the fundamental operation and the relations defined from it, asserted and geometric parthood, synthesis and analysis of the percept lattice |
| [Code mereology](doc/CodeMereology.md) | Mereological operators on aligned `[0, 1]^d` codes (`part`, `degree`, `copart`, `fusion`, `complement`, `identity`) |
| [Nested retention](doc/NestedRetention.md) | Nested occurrence retention in LTM |
| [SymbolFirewall](doc/SymbolFirewall.md) | Governing principle: the boundary between subsymbolic and symbolic computation |
| [Extend](doc/Extend.md) | An operator's fourth use, and the field of understanding |
| [Extend proposal](doc/extend_proposal.md) | Shared `extend()` design proposal for points in conceptual space |

### Language, Attention & Grammar

| Document | Description |
|---|---|
| [Language](doc/Language.md) | The grammar: its layers and operators, and how a sentence is composed and generated |
| [Attention](doc/Attention.md) | Attention, `look`, `act`, and execution schedules |
| [Lexicon](doc/Lexicon.md) | Word-vector store: surface forms, codebook binding, LBG splitting |
| [Operator catalogue](doc/OperatorCatalogue.md) | Every dispatch spelling in `data/complete.grammar` paired with its covering test |
| [Three surfaces](doc/three-surfaces.md) | Historical note on the three parallel surfaces of grammar operations |
| [Selected meaning](doc/SelectedMeaning.md) | Selected linguistic meaning and the one thought controller |
| [Accessible mind](doc/AccessibleMind.md) | Thought operators as effects on the subsystems of the accessible mind |
| [Thought-operator contracts](doc/QueryContracts.md) | Contracts of the thought operators and their grammar-owned catalogue |
| [Query phases](doc/QueryPhases.md) | When query execution is permitted while a sentence is read |
| [Query work](doc/QueryWork.md) | Shared work accounting for a selected thought |

### Logic, Truth & Reasoning

| Document | Description |
|---|---|
| [Logic](doc/Logic.md) | Subsymbolic and symbolic logic operations |
| [Reasoning](doc/Reasoning.md) | Direct and derived truth, the thought episode and its operators, and intuition, understanding and thought |
| [Expectation](doc/ExpectationRetention.md) | Expectation at every level, and the maps that compute it |
| [What and spacetime design](doc/WhatSpacetimeDesign.md) | The question-answering design: the `what` question, queryable spacetime, one understanding with input reconstruction and output construction, the interaction record, and thinking |
| [Thought history](doc/ThoughtHistory.md) | The chronological history of ordinary thought |
| [Taxonomy queries](doc/TaxonomyQueries.md) | PartOf evidence read from the conceptual taxonomy |
| [Existence evidence](doc/ExistenceEvidence.md) | Existence evidence and grammatical descriptions |
| [Forest regularization](doc/forest-regularization.md) | Regularizing the logical forest and eliminating extraneous logic |

### Training, Testing & Evaluation

| Document | Description |
|---|---|
| [Training](doc/Training.md) | Two-phase training, SBOW embeddings, masked prediction modes, lessons and corpora |
| [Valid cognizer](doc/ValidCognizer.md) | The error to minimize: least norm that loses nothing that appears (specified, not built) |
| [Gradient flow](doc/GradientFlow.md) | Which objective trains which parameters |
| [Ergodic](doc/Ergodic.md) | Gradient energy sensor, adaptive exploration, factor-level noise injection |
| [Testing](doc/Testing.md) | The bounded test runner, test tiers, and the rules for tests and measurements |
| [ModelAge](doc/ModelAge.md) | The chart of tasks a model must learn to qualify for a mental age |
| [Continuous school](doc/School.md) | One living student, cached XML corpora, batched checkpoint qualification and within-brick napping |
| [Corpus survey](doc/CorpusSurvey.md) | Survey of developmental, visual (MNIST/EMNIST/Omniglot/Tiny ImageNet/dSprites), Blocksworld, and exam corpora |

### Foundations, Personas & History

| Document | Description |
|---|---|
| [Philosophy](doc/Philosophy.md) | Kant's analysis/synthesis, Ramsey's theoretical roles, Buddhist epistemology (pramana, tetralemma) |
| [Emotions](doc/Emotions.md) | A hypothesis about people: limiting beliefs as limiting logics, and mood as the collapse of four values |
| [Buddhism](doc/Buddhism.md) | Intention, opening look, and Buddhist epistemology connections |
| [Personalities](doc/Personalities.md) | Structural personas and cognitive faculty variations |
| [MachineMinds](doc/MachineMinds.md) | What machine minds are, feel, and know |
| [LLM equivalence](doc/LLMEquivalence.md) | The sense in which a sentence-level model is equivalent to an LLM |
| [Future work](doc/FutureWork.md) | Directions decided but not yet built |
| [Development history](doc/DevelopmentHistory.md) | Superseded mechanisms and measurements, kept as the record |

### Working Plans, Research & Outreach

- Active backlog and roadmap: [todo.md](todo.md)
- Design plans and sweep receipts: [`doc/plans/`](doc/plans/)
- Reference papers and research notes: [`doc/research/`](doc/research/)
- Diagrams and SVG generators: [`doc/diagrams/`](doc/diagrams/)
- Outreach documents: [`doc/outreach/`](doc/outreach/)

## Overview

BasicModel is a parameterized neural architecture that answers the question "what is the truest thing we can say of this experience?".


Model configurations are specified in XML. See [doc/FormalSpec.md](doc/FormalSpec.md) for the compact mathematical specification and [doc/Architecture.md](doc/Architecture.md) for the full design.

Compose fires one operation per round from a joint operation/location softmax.
In training, each sentence runs one greedy complete path (reading, composition,
reconstruction, thought and output) and `explorePaths` alternatives, each
departing once from it. Each stream keeps its strictly cheapest path on
reconstruction plus answer cost, with ties to the greedy path, and the sentence
takes one optimizer step. `architecture.composeTemperature` defaults to `0`
(argmax) and sets the temperature of the training draws; model credit remains
untempered. Evaluation runs the greedy path alone with deterministic logit
argmax. `architecture.reducePressure` defaults to `1` and initializes the
learned gain that raises binary logits as occupancy and deadline urgency grow.
Hard deadlines reserve a slot for the next word and finish each sentence within
its one-slot absolute or three-slot relative end state. See
[Architecture](doc/Architecture.md#whole-paths-and-concept-episodes)
and [Language](doc/Language.md#one-operation-per-round).

## Personas

The architecture can be varied structurally, and each variation is a persona: a mind that differs from the others in one faculty, so that their behavior can be compared. The following personas are currently planned (see [Personalities](doc/Personalities.md)):

- **Basis** — The ordinary mind: multiple epistemic levels, with negation (Not) that
  collapses evidence for and against into one value.
- **Animus** — Animal-like cognition: recursion is impossible, so there is no symbolic structure or
  negation of ideas. Cognition is bound to the present and non-deceptive.
- **Heraclitus** — Keeps an intact parse and working short-term memory within
  each sentence, but there is no memory continuity between sentences,
  which leaves it without a self.
- **Paradox** — Does not have ramsified orders, which permits self-reference and the paradoxes that result from that.
- **Shankar** — This persona learns the Golden Rule for every sentence, meaning that it exchanges the
  subject and object of every learned sentence to create a symmetric (dual-agentive) understanding over verbs.
- **Erasmus** — The mind without negation, inspired by Augustine's view of evil as
  privation. By removing negation from higher-order reasoning, it may be possible to remove the imaginary nature from the relative, thus expressing the perfected nature.
- **Basho** — Basho lowers every sentence to order zero, so it speaks only of concrete events at places and
  times and never states relative truths.
- **Cloud** — Looks at one scene in several ways by shifting attention, which conditions the state of the perception.

## Files

| File | Description |
|------|-------------|
| [bin/train.py](bin/train.py) | Two-phase training orchestrator: embeddings (Phase 1) then model (Phase 2), local or remote via SSH |
| [bin/Models.py](bin/Models.py) | Main entry point: model factory, training loop, `--compare`, optional `--report` |
| [bin/Layers.py](bin/Layers.py) | Layer library: SigmaLayer, PiLayer, ErgodicLayer, LinearLayer, TruthLayer |
| [bin/Spaces.py](bin/Spaces.py) | Space classes: InputSpace, PartSpace, ModalSpace, ConceptualSpace, WholeSpace, OutputSpace |
| [bin/Language.py](bin/Language.py) | Grammar layers and SymbolSpace: parsing and composition |
| [bin/Memory.py](bin/Memory.py) | The stores: STM, MTM, and LTM's two tables (`LTM0` ideas, `LTM1` relation pairs) |
| [bin/embed.py](bin/embed.py) | Word vector training: CBOW/SBOW with negative sampling, `WordVectors` (gensim-compatible `.kv`) |
| [bin/serve.py](bin/serve.py) | HTTP server: OpenAI-compatible `/chat/completions` endpoint for WikiOracle integration |
| [data/](data/) | XML model configurations |
| [doc/Architecture.md](doc/Architecture.md) | Algorithm details: Sigma/Pi layers, ergodic exploration, gradient energy sensor |
| [doc/Componentization.md](doc/Componentization.md) | Software ownership, consolidation targets, and extraction gates |
| [doc/Params.md](doc/Params.md) | Full XML parameter reference |
| [doc/Training.md](doc/Training.md) | Embedding pretraining, CBOW/SBOW, masked prediction, `<trainEmbedding>` modes |
| [doc/Installation.md](doc/Installation.md) | Setup, Makefile targets, train.py options, remote training |
| [test/](test/) | Unit tests |

## Quick Start

External MNIST CSVs and the first FineWeb shard are downloaded and verified by
`.venv/bin/python bin/prepare_data.py`, using the URLs, sizes and hashes in
`data/external-files.json`. They remain local and ignored. Tests that need an
absent file skip with this preparation command; tests do not download data.
Stored research papers and locally produced weights remain in the repository.

```bash
# Set up virtual environment
make install

# Run a single model
make xor            # data/MM_xor.xml
make mnist          # data/mnist.xml (prepare the external data above first)

# Compare two models side-by-side (XML1 and XML2 have no defaults)
make compare XML1=data/ergodic.xml XML2=data/ergodic-only.xml

# Run tests
make test

# Generate PDF documentation
make doc
```

## XML Configuration

Models are configured via XML files in `data/`. Training and data parameters live in nested sub-elements:

```xml
<model>
  <architecture>
    <ergodic>false</ergodic>
    <weightsPath>output/BasicModel.ckpt</weightsPath>

    <data>
      <dataset>xor</dataset>        <!-- xor | mnist | text | curriculum | inline | math | ... -->
      <dataType>numeric</dataType>  <!-- embedding | numeric -->
    </data>

    <training>
      <numTrials>1</numTrials>
      <numEpochs>20</numEpochs>
      <batchSize>10</batchSize>
      <learningRate>0.001</learningRate>
      <certainty>false</certainty>
      <autoload>true</autoload>
      <autosave>false</autosave>
    </training>
  </architecture>

  <InputSpace> ... </InputSpace>
  <PartSpace> ... </PartSpace>
  <ConceptualSpace> ... </ConceptualSpace>
  <WholeSpace> ... </WholeSpace>
  <OutputSpace> ... </OutputSpace>
</model>
```

See [doc/Params.md](doc/Params.md) for the full parameter reference.

## Output

Runs produce an HTML report only when `Models.py` is invoked with `--report`
(the `make compare` target does this). Reports are timestamped under `output/`
and may include:

- **Error per Epoch** -- training and test loss curves
- **Accuracy per Digit** -- per-class breakdown for digit/classification configs

In compare mode, overlay plots show combined loss and accuracy across models
when report generation is enabled.
