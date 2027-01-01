# Continuous school training

Curriculum structure, game formats, operator gating, and certification criteria
are governed by [LessonPlan.md](LessonPlan.md) as the single source of truth.

`Teacher.school` keeps one student and one optimizer across the curriculum.
At each stage it writes the cumulative operator menu and training XML path,
then applies that recipe with `BasicModel.configure_stage`. This public method
preserves parameter identities, vocabulary and retained memories; it rejects
architecture changes between stages. The teacher never changes operator
buffers directly.

The default cached corpus is `output/school/corpus/<stage>/`. Generate it
before training, or let the first school run create it:

```sh
.venv/bin/python3 bin/Assessment.py --generate-corpus output/school/corpus --count 32 --batch-size 48
.venv/bin/python3 bin/Teacher.py --school --gate --batch-size 48 --corpus output/school/corpus
```

Each manifest records the generator fingerprint, requested sizes and SHA-256
hashes of both XML files. Subsequent runs verify and reuse these files. A
changed recipe or corrupted file raises an error; use a separate corpus
directory for a different generation recipe. Finite authored training sets
repeat whole conversations to fill batches. Rehearsal interleaves earlier
training conversations, preserves hard episode boundaries and fills the last
batch. Held-out conversations are never added to training.

Every stage saves its own `checkpoint.ckpt` and XML recipe under
`output/school/<student-type>/stages/<stage>/`. `Assessment.qualify_suites`
loads that checkpoint once for the current and all prior retention suites.
It calls the public `conversations` interface, grouping compatible episodes
by turn count, modality and trust, with independent lanes and hard resets
between conversations. Reports use only returned text, public XML and each
suite's `rounds.csv`. The last certified checkpoint remains authoritative
when a later stage fails. After qualification and retention both pass, the
school records the highest complete prefix of the age chart on the student
and in the examined checkpoint. This metadata update does not rerun sleep
or change the examined weights. Passing an isolated later lesson cannot
supply a missing prerequisite.

With `<architecture><napping>true</napping>`, training records sentence-boundary
consolidation inside the brick. Finished STM primitives and ordered operand
links supply S0/S1 presentations to the existing concept expectation reader
and conceptual Sigma/Pi ladder. Completion and trust tensors mask local
learning; unfinished and padded lanes receive no credit. The proposals publish
with the brick's existing checked learning transaction. This directive adds
no host `nap()` call per sentence or brick and does not run during evaluation.
Changing the directive invalidates the compiled program.

Explicit `model.nap(row_start=..., optimizer=..., clarify=False)` remains the
bounded public suffix-maintenance API, including its ordinary host admission
and dictionary-based consolidation. It is separate from automatic training
presentation credit. Full offline `sleep()` retains its existing behavior.

CPU verification:

```sh
BASICMODEL_DEVICE=cpu .venv/bin/python3 -m pytest test/test_decoupled_school.py test/test_teacher_gate.py test/test_mental_age.py test/test_visualize_blackbox.py test/test_continuous_brick.py test/test_doc_links.py -q
BASICMODEL_DEVICE=cpu PYTHONPATH=bin:test .venv/bin/python3 test/check_ring_parity.py --engine scan-cpu --out output/school-ring-parity
```

Use a new `--out` directory for each parity run. GPU integration uses
`make age_gate` and `make speed_gate`; CPU parity does not establish GPU
throughput or developmental certification.
