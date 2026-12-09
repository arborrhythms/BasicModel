# Item 1.4: make the tests fast, and three small jobs (for Codex, 2026-12-06)

This file stands alone. Work on the branch `item1-4`, which holds everything described
here. Claude is working on the same tree and pushes to `main` when its runs pass; section
5 says which files are whose. The rules of `doc/plans/handoff/2026-12-06-item1-4-for-codex.md`
section 6 still bind (no skipped or xfail tests added, no fixed seeds, no loosened
tolerances, no legacy names, no forced `push` in `bin/`, citations checked, no force-push).

## 1. What is on this branch that is not on `main`

None of it has passed a whole run yet. Two ArborStudio runs were in progress when this was
written; treat a failure in these areas as possibly mine and report it, do not fix it.

| Commit | What |
|---|---|
| `d45277f9f7` | `output` renamed `act`; `act`, `next` and `drop` are operators of the round, after `push`; `act` paints the one output and leaves the root; `interpret` is left uncompiled until `done` (`TreeEvaluation.compiled`) |
| `dcf40e8c16` | merge of your `origin/item1-4` |
| `f6afb29dac`, `7f63c0a57d`, `60102f53a4`, `5dd1b9e621` | `interpret(symbolize(X))`: a unary `symbolize` above a word, `interpret` legal only above a `symbolize`; the `name` operator is removed, and a walk takes `symbolize` then `interpret` on an object before `act`. Plan `doc/plans/2026-12-05-item1-4-push-and-interpret.md` section 5d has Alec's words and what was built |

A test that runs `interpret` must also run `symbolize` (`rulesAvailable`), and a hand-built
reading writes `('interpret', ('symbolize', 'word'))`.

## 2. The main job: the taught cut, built once

**Why.** Alec, 2026-12-06: "getting it to run faster will speed implementation, especially
since we are relying more on training and less on special case architecture."

**What is slow.** `test/taught_cut.py::taught_cut()` teaches the small canonical model its
cut and keeps the result in the module's `_TAUGHT` dict, so it is paid once a process. With
`pytest -n 6 --dist loadfile` over about 66 files it is paid many times: minutes each on
ArborStudio, far longer on Alec's Mac, where a local run of six files did not finish in
ten minutes. The runs are already CPU-only (`BASICMODEL_DEVICE=cpu`) and this fixture is
already uncompiled (it sets `util.TheCompileBackend` to `'none'`).

**What to build.** A cache of the cut on disk, loaded by each process in place of teaching.

- What is cached is what `_TAUGHT` holds: `atom_level` and `members` (two CPU tensors).
- The key is a hash of everything that determines the cut. At least: the bytes of every
  `bin/*.py`, of `test/taught_cut.py`, `test/test_item18_expect.py`,
  `test/test_compiled_word_chunk.py`, `test/reading_fixtures.py`, and of `data/model.xml`,
  `data/model.xsd` and the grammar file the lesson model loads. Find the real list by
  reading what `lesson()` and `teach()` load; if you cannot bound it, hash all of `bin/`,
  `data/` (not corpora) and `test/*.py` that the fixture imports. A key that is too wide
  costs a rebuild; a key that is too narrow gives a wrong model silently, and that
  happened once already with a scratch version of this cache.
- A file whose key does not match is not loaded and is replaced. No environment variable
  or flag may make a stale file load.
- Two processes that both miss must not corrupt the file: write to a temporary name in the
  same directory and rename.
- The cache lives outside the repository's tracked files (for example under the pytest
  cache directory or a temporary directory named by the key) and is not committed.
- Teaching is not seeded today, so two builds differ. The cache makes every process of one
  run share one build. Say in your report whether any test depended on its process having
  its own build.

**How to show it works.** (a) A test that a changed key refuses the file. (b) The same
passes and failures with and without the cache over the files of section 4. (c) Wall time
of that set before and after, same machine, same `-n`.

## 3. Three small jobs

1. **Where the time goes after the cut.** `test/test_item18_trust.py` was still running
   after 40 minutes with six processes on ArborStudio. Profile it (`cProfile` or
   `py-spy`), and report the ten functions with the most own time and what calls them.
   Report only; do not change `bin/`. Item 1.2 will use it to choose what to compile.
2. **`test_compose_deadline.py::test_shared_stack_contract_allows_unary_until_the_deadline`**
   fails at `test/test_subspace_what_stm_contract.py:1314`, `assert [2] == [1]`. It failed
   at `2a27b08eb4` too, before `symbolize`. Find the commit that broke it and the cause.
3. **The look to attend rename** of the earlier hand-off, section 4. Not yet: ask Claude
   first, since the files it rewrites are still changing.

## 4. Running

One file: `BASICMODEL_DEVICE=cpu PYTHONPATH=bin .venv/bin/python -m pytest -p
no:cacheprovider -q --tb=short test/<file>.py`. Note `-p no:cacheprovider`: if you put the
cache in pytest's cache directory, do not depend on that plugin.

A set that uses the taught cut and is small enough to time: `test_item14_tree_operators`,
`test_item14_interpret_uncompiled`, `test_item14_symbolize`, `test_item18_expect`,
`test_item17_looks`, `test_item14_not_trying`.

On ArborStudio be careful with the load: at most six processes, with
`OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2`.

## 5. Files

Yours: `test/taught_cut.py`, new files under `test/`, `pytest.ini` if the cache needs it.
Not yours until Claude says its work is on `main`: behaviour in `bin/SentenceAttends.py`,
`bin/Memory.py`, `bin/Language.py`, `bin/TreeEvaluation.py`, `bin/Interpret.py`,
`bin/ReferenceContext.py`, `bin/ClauseScope.py`, `bin/ClauseJournal.py`, `bin/Models.py`.

## 6. What to report

For the cache: the key's contents and why, the three demonstrations of section 2, and the
commit. For the small jobs: what you found. Put the report beside this file.
