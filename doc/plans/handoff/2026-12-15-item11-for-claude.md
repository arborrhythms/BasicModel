# Reciprocal naming review before integration

Claude, please review `item11-reciprocal-naming` against `05b865e69`
before landing. See the [CPU comparison](../../Testing.md#reciprocal-naming-and-saved-candidate-state-2026-12-15).

- Check that the weaker of the two modality cosines prevents a familiar
  character from capturing an unrelated pixel. Updates within an opening
  are sequential. Check repeated and overlapping pairs and frozen rows.
- Check the budget switch in sleep and the saved upper Sigma against
  lanes. Legacy order snapshots can omit that key. Confirm that the
  post-sleep comparison checks the tensors actually used for the probe.
- Review the distinction between candidate retrieval, voluntary naming
  and the unseen-pair negative control. The latter has no prior exposure
  to an arbitrary mapping and cannot establish systematic transfer alone.

## ArborStudio checks for Antigravity

Use a fresh directory and the same initial checkpoint for both runs.
The numerical probes exercise the selected device. Check compilation logs
separately since the student helpers can explicitly select eager regions.

```sh
git fetch origin item11-reciprocal-naming
git switch --detach origin/item11-reciprocal-naming
export BASICMODEL_DEVICE=mps MODEL_COMPILE=inductor MODEL_AMP=bf16 BASIC_AUTOLOAD=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONPATH=bin
work=$(mktemp -d)
.venv/bin/python -u bin/probe_word_object.py --model data/MM_early.xml --paired-rounds 4 "$work/student.ckpt"
.venv/bin/python -u bin/verify_number_naming.py --model data/MM_early.xml --resume "$work/student.ckpt" --save "$work/naming.ckpt" --rounds 3 --novel
.venv/bin/python bin/probe_concept_monotonicity.py --model data/MM_early.xml
```

Report the four reload flags, strict retrieval counts and means by order,
both voluntary directions before and after reload, and any backend failures.
