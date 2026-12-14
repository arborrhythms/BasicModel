# Swiss AI Initiative: small compute project request (draft)

Principal investigator: Alec Rogers (ArborRhythms)\
Call: [Swiss AI Initiative](https://www.swiss-ai.org/compute-grants), Call for Small Projects (at most 32,000 GPU hours, reviewed monthly)\
Requested: 32,000 GPU hours on Alps (Grace-Hopper nodes), 12 months

## The assumption this draft rests on

It is written for a date a few months from now and assumes that by then a
BasicModel checkpoint matches NanoChat's default depth-20 model on the
shared measures under "Preliminary results". That has not happened. On
2026-12-14 the model's assessed age is 0.0 and it reads 0.12 sentences per
second on one CPU thread
([Testing](../Testing.md#mental-age-and-sustained-speed-on-cpu-2026-12-14)).
Every sentence marked *[to measure]* must be replaced by a measured number
before this is sent, and the request should not be sent if the assumption
fails.

## To settle before submitting

- **Eligibility.** The Swiss AI page does not state who may apply to the
  small call. The separate CSCS small-project scheme (8,000 node hours) asks
  for a principal investigator from the Swiss user community holding at
  least a postdoctoral position at an academic institution. An academic
  host may be needed.
- **The call's own template.** Its instructions are in a document linked
  from the compute-grants page and were not read for this draft. The
  headings below follow the CSCS small-project form (abstract, goals,
  methods and parallelization, technical report with benchmarks and the
  justified request; five A4 pages, with a CV and publication list).
- **Size.** The earlier draft asked for about 50,000 GPU hours, above the
  small call's limit.
- **Advisors.** The earlier draft named four proposed advisors. They are
  left out here until each has agreed to be named.
- **The budget's cost ratio**, explained under "Resource request".

## Project title

Does a Grammar-Structured, Inspectable Language Model Scale? BasicModel against NanoChat from 0.5 to 2 Billion Parameters

## Short abstract

BasicModel is an open-source language model that is not a transformer. It
reads a sentence by composing typed concepts under an explicit grammar,
keeps evidence for and against each concept on separate channels, and can
run its layers in reverse to reconstruct its input. A checkpoint of about
*[to measure]* parameters now matches NanoChat's depth-20 model, the
reference small transformer, on held-out next-word prediction and on
NanoChat's own evaluation suite. That single point says nothing about
scaling, and scaling is the property on which every practical use depends.
We request 32,000 GPU hours to train both architectures at four matched
sizes on the same data, and to answer one question: as parameters and
tokens grow, does the structured model's quality per GPU hour keep pace
with the transformer's, fall behind, or pull ahead? We also measure what
the structure buys at each size: silence in place of unsupported answers,
and reasoning that can be inspected. All code, checkpoints and results
will be released openly.

## Scientific goals and objectives

1. **Scaling curve.** Train BasicModel and NanoChat at four sizes on the
   same FineWeb-Edu shards and report quality against parameters, tokens
   seen and GPU hours, with three unseeded runs per point.
2. **Where the cost goes.** Profile the serial word loop on Grace-Hopper
   nodes and report what fraction of the gap to the transformer is
   scheduling and what fraction is arithmetic.
3. **What the structure buys.** At each size, measure the rate of
   unsupported answers, contradiction between a statement and its denial,
   and whether the model's stated evidence matches what it was shown.
4. **One trained model, several minds.** At the reference size, derive the
   project's personas from one checkpoint by changing one faculty each
   (negation, symbols, the grammar of speech) and compare them on the same
   held-out questions ([Personalities](../Personalities.md)).
5. **A judge outside the model.** Use Apertus 8B as an independent scorer
   of the answers and as a multilingual reference, so that no result rests
   on the model grading itself.

## Preliminary results

*[to measure]* All figures in this section are placeholders for the
checkpoint this draft assumes.

| Measure | NanoChat depth 20 | BasicModel |
| --- | ---: | ---: |
| Parameters | 560,988,160 | *[to measure]* |
| Training tokens | 11,219,763,200 | *[to measure]* |
| Hardware and time | 8 H100, about 3 h 51 min | *[to measure]* |
| CORE (base model) | 0.22 | *[to measure]* |
| ARC-Easy / ARC-Challenge (after fine-tuning) | 0.3876 / 0.2807 | *[to measure]* |
| MMLU / GSM8K / HumanEval (after fine-tuning) | 0.3151 / 0.0455 / 0.0854 | *[to measure]* |
| Next word from 16 candidates, held-out FineWeb-Edu | *[to measure]* | *[to measure]* |

The NanoChat column is from its author's published run
([Karpathy, "Introducing nanochat"](https://github.com/karpathy/nanochat/discussions/1));
the code is MIT-licensed, uses a 65,536-token vocabulary and trains on
rows of 2,048 tokens. The last row is this project's own comparison, which
scores both models on the same candidates
([pilot design](../DevelopmentHistory.md#question-and-falsifiable-first-milestone)).

## Methods, algorithms and parallelization

**Models.** NanoChat is trained unchanged from its public repository at
depths chosen to give about 0.25, 0.56, 1 and 2 billion parameters.
BasicModel is trained at the same four parameter counts by widening its
concept and symbol stores; its configuration is one XML file per size.

**Data.** FineWeb-Edu as repackaged for NanoChat, with the same train and
held-out split for both models. No new data is collected.

**Measures.** NanoChat's suite (CORE, ARC, MMLU, GSM8K, HumanEval), the
16-candidate next-word task, reconstruction error of the input, and the
three structural measures of goal 3. Results are reported for every run;
no seed is chosen and no run is discarded.

**Parallelization.** NanoChat uses data-parallel training across the four
GPUs of a node and across nodes. BasicModel's word loop is a recurrence:
positions within a sentence cannot be parallelized, sentences can. It
trains with one process per GPU, each holding a large batch of sentences,
and synchronised gradients. Its throughput levers are known and listed in
[FutureWork](../FutureWork.md#throughput-levers-for-the-serial-loop).

**Memory.** The largest present configuration peaks at 14.2 GB of host
memory on CPU. On a Grace-Hopper socket (96 GB of GPU memory, 128 GB of
host memory) the 2-billion-parameter size is expected to fit one process
per GPU. *[to measure]*

**Software.** PyTorch, with compiled graphs where the word step permits.
The code has run on Apple silicon and x86; the ARM build on Alps is part
of the first month's work.

## Technical report: benchmarks and resource request

**Benchmark basis.** NanoChat's depth-20 run used 8 H100 GPUs for 3 h
51 min, about 31 GPU hours for 11.2 billion tokens. Alps' Grace-Hopper
nodes carry four H100-class GPUs each. BasicModel's cost per token on a
GPU is *[to measure]*.

**Resource request.** The figures are planning allocations, not
measurements. They allow BasicModel up to about ten times NanoChat's GPU
hours at equal size and tokens; if the measured ratio is higher, the
largest size is dropped before the number of runs is reduced.

| Work | GPU hours |
| --- | ---: |
| Port to Alps, profiling and throughput work | 3,000 |
| NanoChat baselines, four sizes, three runs each | 2,000 |
| BasicModel, four sizes, three runs each | 18,000 |
| Personas and ablations at the reference size | 5,000 |
| Evaluation, including Apertus 8B as judge | 2,000 |
| Reserve for reruns | 2,000 |
| **Total** | **32,000** |

**Storage.** Under 5 TB: the dataset shards, twelve checkpoints per
architecture and the logs.

**Schedule.** Months 1 to 2, port and profile. Months 3 to 7, the two
scaling ladders. Months 8 to 10, personas and structural measures. Months
11 to 12, evaluation, report and release.

## Relevance to the Swiss AI Initiative

Apertus is an open, multilingual model released for public benefit. This
project tests an open alternative to the transformer at a size where the
answer is still cheap, and reports the answer either way. A negative
result, that the structured model does not scale, is as useful to the
community as a positive one and will be published in the same detail. The
work is part of WikiOracle, an open project on truth-maintaining knowledge
systems, discussed publicly by the author with the Wikipedia, EFF and
Solid communities.

## Expected outcomes

- Scaling curves for both architectures, with every run reported.
- Open checkpoints at four sizes, with the configurations that made them.
- A technical report on cost, quality and the structural measures.
- A public write-up for open-knowledge communities.

## Ethical and open-science commitments

All code, checkpoints and results are released under permissive open
licences. No new data is collected and no personal data is used. The
project's emphasis is on auditability: explicit evidence for each answer,
and silence where nothing is concluded.
