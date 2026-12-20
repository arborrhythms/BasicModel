"""Run the same public training documents and private grading split per branch.

Use a fresh output directory. Every run receives the same newly drawn trial
seed. The held-out grader counts unresolved mentions and collisions as misses.
"""
import argparse
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def scores(results):
    """Keep the conflict control separate from the unambiguous cases."""
    totals = {}
    for row in results:
        key = row['family']
        result = row['binding'] if key == 'pronoun' else row['rows']
        if result is None:
            raise ValueError(f'No target for {key}')
        bucket = totals.setdefault(key, dict(cases=0, resolved=0, correct=0))
        bucket['cases'] += 1
        bucket['resolved'] += int(result['resolved'])
        bucket['correct'] += int(result['correct'])
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--epochs', type=int, default=1)
    parser.add_argument('--normalize-concepts', action='store_true')
    parser.add_argument('--trial', type=int)
    parser.add_argument('--smoke', action='store_true', help='one small batch per arm, never a graduation result')
    args = parser.parse_args()
    if min(args.batch_size, args.epochs) < 1:
        parser.error('positive batch size and epochs required')
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    seed = secrets.randbits(32) if args.trial is None else args.trial
    run = dict(trial=seed, smoke=args.smoke, arms={})
    env = dict(os.environ, BASIC_AUTOLOAD='0', PYTHONPATH='bin:test')
    def launch(label, *command):
        with (out/(label+'.log')).open('w') as log:
            subprocess.run([sys.executable, *command], env=env, cwd=ROOT, stdout=log,
                           stderr=subprocess.STDOUT, check=True)
    launch('mechanisms','-m','pytest','-q','test/test_identity_credit.py',
           'test/test_item10_direct_recall.py','test/test_parthood_lesson.py',
           'test/test_activation_placement.py',
           'test/test_parallel_wff.py::test_bind_without_critic_and_saturated_or_wide_mention_banks')
    identities = None
    for arm in ('control', 'local', 'cost', 'bind'):
        directory = out/arm
        launch(arm, 'test/identity_measurement.py','--out',str(directory),'--stage5',arm,
               '--seed',str(seed),'--epochs',str(args.epochs),'--batch-size',str(args.batch_size),
               *(['--normalize-concepts'] if args.normalize_concepts else []),
               *(['--limit',str(args.batch_size),'--train-limit',str(args.batch_size)] if args.smoke else []))
        report = json.loads((directory/'results.json').read_text())
        check = (report['corpus_sha256'], [r['id'] for r in report['results']])
        if identities is not None and identities != check:
            raise ValueError('different held-out documents')
        identities = check
        run['arms'][arm] = scores(report['results'])
        (out/'ablation.json').write_text(json.dumps(run, indent=2)+'\n')
    print(json.dumps(run))
    if not args.smoke:
        for family in ('pronoun','determiner','determiner_conflict','same_kind'):
            actual = run['arms']['bind'][family]['correct']
            if not actual or actual < run['arms']['control'][family]['correct']:
                raise SystemExit('No correct held-out answers or regression in '+family)


if __name__ == '__main__':
    main()
