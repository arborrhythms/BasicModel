# Item 0.5 — Teach and certify childhood

**Exit criterion.** Two independently initialized BasicModel students each
progress from their opening assessment through age 5.00, retaining earlier
skills after consolidation and fresh reload. Develop the Teacher and
Assessment tools by teaching these students. A working runner alone cannot
complete this item. Ages are milestones on the [model chart](../ModelAge.md).

## One student, one course

[Teacher](../../bin/Teacher.py) owns practice, review, consolidation and
resume. Give its age lessons, [multimodal stages](../../bin/AssessmentStages.py)
and [synthetic mathematics](../../bin/SyntheticMath.py) one schedule on the
same student. [Assessment](../../bin/Assessment.py) alone awards age, using
complete consecutive groups in the [chart](../../data/lessons/age-chart.json).
Report stage mastery separately. Passing an advanced exercise cannot cover
a missed earlier ability.

Use disjoint training, validation and final exam material. Build parallel
validation forms for chart tasks before using their results to steer teaching.
Teacher may see validation scores and the first unmet skill. Reserve the
immutable exam for the end. Freeze the candidate checkpoints before examining
them and never use exam answers to select lessons or checkpoints.

1. Assess the opening student. Teach the first unmet skill through the
   ordinary sensory and motor paths. Start with the existing 1.50 barrier.
   When ten echoes pass but the contextual answer fails, vary the named
   object while holding “What is this?” fixed. Verify transfer to unseen
   combinations and record the actual replies separately from echoes.
2. Once earlier skills exist, mix 80% new practice with 20% review drawn
   across all mastered stages. At each advance, check every earlier group.
   If any ability regresses, pause advancement and rehearse it. Preserve the
   last certified checkpoint and log the failed attempt.
3. Run bounded Sleep consolidation, reassess, save and reload into a fresh
   process. Require the same qualifying age and retained skills. Resume from
   that student, including the course position, review history and optimizer
   or local learning state. Test interruption against uninterrupted training.
4. Stop at the first unmet requirement when the budget runs out. Report the
   attained age, first failure and any unavailable measurements separately.

## Milestones to demonstrate

These are checkpoints along the course. Include every intervening chart row.
Record companion skills separately so a chart score cannot imply mastery
of something the chart never asked.

| Age | Chart evidence | Companion evidence |
|---|---|---|
| 0.70–1.00 | Delayed recall 8/8, forms 8/8, voluntary echo 19/19 | Distinguish delayed answers from copying the current cue |
| 1.50 | Ten echoes and the contextual name, 11/11 | Grounded number naming 11/11 both ways, novel controls 0/4 each way, no novel admissions |
| 1.70–2.00 | Twenty words, two-word echo, who did what | Object permanence and embodied action. Teach only the first mirror stage and reserve the second for examination |
| 2.25–5.00 | Properties, relations, negation, pronouns, counting, longer sentences and reading | Transfer across unfamiliar objects, scenes and word combinations |

## Prepare the next run

- Establish correctness first on small CPU lessons. Then use packed B=48,
  S=4 native bricks on ArborStudio with the local learning settings from
  [Item 0.1](2026-12-21-item-01-multimodal-math-curriculum.md).
  Preserve per-student context and delayed answers across lane rollover.
  Compare matched lessons against the serial reference. Measure useful
  training words/s and elapsed time including validation, Sleep and saves.
- Remove the assessment barrier at 6.00 before starting the long run.
  Today the embedding student receives “unavailable” on exclusive or.
  Present all four input pairs to that same student through its ordinary
  modalities, score its own scalar reply and require chart MSE
  strictly below 0.20. Test the assessor against correct, wrong and absent responses.
  Keep the separate two-input model as a diagnostic. It cannot earn age
  for another student. Passing age 6.00 belongs to the longer course.
- Publish per-student transcripts with configuration, split identities,
  lesson counts, scores before and after Sleep and reload, time and peak
  memory. Preserve failed runs. Record mechanism defects for the existing
  [repair queue](../FutureWork.md) without weakening the tests.

Item 0.1 then runs the full curriculum from a fresh start toward age 22.00.
Keep the certified checkpoints for comparisons. Once an older Basic mind
retains its earlier abilities, begin [personality development](../Personalities.md).
Compare personalities on common experiences. Basho can share Basic's cognition
while restricting expression. For Erasmus and Animus, verify what transfers
under their different cognitive constraints before reusing learned weights.
