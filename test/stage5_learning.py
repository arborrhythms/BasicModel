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
    parser.add_argument('--two-way-pump', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--normalize-concepts', action='store_true')
    parser.add_argument('--bias', choices=('unit','inherited','both'), default='unit')
    parser.add_argument('--age-gate', action='store_true', help='fresh MM_early reload per bias')
    parser.add_argument('--trial', type=int)
    parser.add_argument('--smoke', action='store_true', help='one small batch per arm, never a graduation result')
    args = parser.parse_args()
    if min(args.batch_size, args.epochs) < 1:
        parser.error('positive batch size and epochs required')
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    seed = secrets.randbits(32) if args.trial is None else args.trial
    run = dict(trial=seed, smoke=args.smoke, two_way_pump=args.two_way_pump, arms={})
    env = dict(os.environ, BASIC_AUTOLOAD='0', PYTHONPATH='bin:test')
    def launch(label, *command):
        with (out/(label+'.log')).open('w') as log:
            subprocess.run([sys.executable, *command], env=env, cwd=ROOT, stdout=log,
                           stderr=subprocess.STDOUT, check=True)
    failures = []
    try:
        launch('mechanisms', '-m', 'pytest', '-q', 'test/test_identity_credit.py',
               'test/test_item10_direct_recall.py', 'test/test_parthood_lesson.py',
               'test/test_activation_placement.py',
               'test/test_parallel_wff.py::test_bind_without_critic_and_saturated_or_wide_mention_banks')
    except subprocess.CalledProcessError as error:
        # Keep the failure binding while collecting independent lesson receipts.
        failures.append(('mechanisms', error.returncode))
    identities = None
    for bias in (('unit','inherited') if args.bias == 'both' else (args.bias,)):
        inherited = bias == 'inherited'
        prefix = bias+'-' if args.bias == 'both' else ''
        if args.age_gate:
            from xml.etree import ElementTree as ET
            recipe = ET.parse(ROOT/'data/MM_early.xml')
            arch = recipe.find('architecture')
            for key, value in [('NormalizeConcepts', True), ('twoWayPump', args.two_way_pump), ('normalizationBias', True),
                               ('normalizationUnexplainedMass', inherited)]:
                node = arch.find(key)
                if node is None:
                    node = ET.SubElement(arch, key)
                node.text = str(value).lower()
            model = out/(bias+'.xml')
            recipe.write(model, encoding='unicode')
            dest = out/(bias+'-age')
            try:
                launch(bias+'-age', 'bin/Teacher.py', '--model', str(model), '--output', str(dest),
                       '--gate', '--min-age', '1.00', '--epochs', '2', '--sigma-pi-cost-critic')
            except subprocess.CalledProcessError as error:
                failures.append((bias+'-age', error.returncode))
            if (dest/'gate.json').is_file():
                run.setdefault('age', {})[bias] = json.loads((dest/'gate.json').read_text())
        for arm in ('local', 'cost', 'bind'):
            label = prefix + arm
            directory = out/label
            launch(label, 'test/identity_measurement.py','--out',str(directory),'--stage5',arm,
                   '--seed',str(seed),'--epochs',str(args.epochs),'--batch-size',str(args.batch_size),
                   *(['--normalize-concepts'] if args.normalize_concepts or args.bias != 'unit' or args.age_gate else []),
                   '--two-way-pump' if args.two_way_pump else '--no-two-way-pump',
                   *(['--unexplained-mass'] if inherited else []),
                   *(['--limit',str(args.batch_size),'--train-limit',str(args.batch_size)] if args.smoke else []))
            report = json.loads((directory/'results.json').read_text())
            check = (report['corpus_sha256'], [r['id'] for r in report['results']])
            if identities is not None and identities != check:
                raise ValueError('different held-out documents')
            identities = check
            run['arms'][label] = scores(report['results'])
            (out/'ablation.json').write_text(json.dumps(run, indent=2)+'\n')
        if not args.smoke:
            for family in ('pronoun','determiner','determiner_conflict','same_kind'):
                actual = run['arms'][prefix+'bind'][family]['correct']
                if not actual or actual < run['arms'][prefix+'local'][family]['correct']:
                    failures.append((bias, family))
    run['failures'] = failures
    (out/'ablation.json').write_text(json.dumps(run, indent=2)+'\n')
    print(json.dumps(run))
    if failures:
        raise SystemExit(f'Stage 5 gate failures in {failures}')


if __name__ == '__main__':
    main()
