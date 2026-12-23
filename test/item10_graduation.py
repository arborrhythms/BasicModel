"""Sequential Item 1.0 ArborStudio receipts. Run from BasicModel with a fresh output path."""
import argparse
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys


def cases(root, trial):
    # Pair all arms within one fresh run.
    parity = ['test/check_ring_parity.py', '--batch-size', '2', '--depth', '2',
              '--rounds', '32', '--trial', str(trial)]
    for engine, flags in (
        ('mlx-native', '--dynamic --parallel-wff --compare-drain --audit-learning '
                       '--sigma-order 0 --audit-sigma-steps 256 --audit-coverage'),
        ('mlx-brick', '--unexplained-mass --audit-places'),
    ):
        yield engine, {}, parity + ['--engine', engine, *flags.split(), '--out', str(root/engine)]

    # Also replay the original single-direction failure without changing
    # the new default for any other gate.
    yield 'historical-drain', {}, parity + [
        '--engine', 'mlx-native', '--no-two-way-pump', '--dynamic', '--parallel-wff',
        '--compare-drain', '--audit-learning', '--sigma-order', '0',
        '--audit-sigma-steps', '256', '--audit-coverage', '--out', str(root/'historical-drain')]

    bench = ['test/bench_tree_pump.py', '--batch-size', '48', '--sentences-per-brick', '4',
             '--seed', str(trial), '--sigma-pi-cost-critic']
    warm = ['--prewarm-native', '--require-warm']
    native = dict(MODEL_COMPILE='mlx-native', MLX_MAX_FUSE_DISTANCE='8',
                  BASICMODEL_MLX_SUPERSTEP='4', BASICMODEL_MLX_EVAL_EVERY='16',
                  BASICMODEL_MLX_LAYOUT_CAPACITY='64')
    yield 'speed', native, bench + ['--bricks', '10', *warm]
    yield 'profile', dict(native, BASICMODEL_MLX_AUDIT='1'), bench + [
        '--bricks', '10', *warm, '--host-profile', str(root/'host')]
    for limit in ('128', '1024', '0'):
        yield 'cache-' + limit, dict(MODEL_COMPILE='mlx-brick', BASICMODEL_MLX_CACHE_LIMIT_MIB=limit, BASICMODEL_PROFILE_STAGES='1',
                                     BASICMODEL_MLX_AUDIT='1'), bench + ['--bricks', '4', *warm]
    dynamic = bench + ['--bricks', '4', '--dynamic-batch-rounds', '120']
    packed = dynamic + ['--parallel-wff', '--pack-drain']
    for label, args in [('serial', dynamic), ('parallel', dynamic + ['--parallel-wff']),
                        ('packed', packed + ['--require-warm']),
                        ('retention', packed + ['--audit-retention'])]:
        yield label, dict(MODEL_COMPILE='inductor'), args
    for label, flags in [('placement', ['--activation-placement']),
                         ('two-way', ['--two-way-pump', '--normalize-concepts'])]:
        yield label, native, bench + ['--bricks', '4', *warm, *flags]
    yield 'hubs', {}, ['-m', 'pytest', '-q', 'test/test_item10_admission.py',
                        'test/test_item10_direct_recall.py', 'test/test_parallel_wff.py']
    yield 'factorial', {}, ['test/learning_factorial.py', '--out', str(root/'factorial'),
                            '--trial', trial, '--batch-size', '4', '--depth', '2', '--bricks', '2']
    for label, flags in [('baseline', ['--no-two-way-pump']), ('candidate', ['--two-way-pump'])]:
        yield label, {}, ['test/stage5_learning.py', '--out', str(root/label), '--trial', trial,
                          '--bias', 'both', '--age-gate', '--normalize-concepts', *flags]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--only', nargs='+', help='Run selected hardware cases in suite order')
    args = parser.parse_args()
    root = args.out.resolve()
    trial = str(secrets.randbits(32))
    jobs = list(cases(root, trial))
    if args.only:
        unknown = set(args.only) - {name for name, _, _ in jobs}
        if unknown:
            parser.error(f'Unknown cases: {sorted(unknown)}')
        jobs = [job for job in jobs if job[0] in args.only]
    if not args.dry_run:
        if os.getenv('BASICMODEL_DEVICE') != 'mps' or os.getenv('MODEL_AMP') != 'bf16':
            parser.error('ArborStudio requires explicit MPS bf16')
        root.mkdir(parents=True, exist_ok=False)
    results = {}
    for name, settings, command in jobs:
        print(name, settings, *command, flush=True)
        if args.dry_run:
            continue
        from sweep_mlx_flags import environment
        env = environment({'MODEL_COMPILE': 'none', **settings})
        path = root/(name + '.log')
        with path.open('w') as log:
            status = subprocess.call([sys.executable, *command], env=env, stdout=log,
                                     stderr=subprocess.STDOUT)
        lines = path.read_text(errors='replace').splitlines()
        steady = [json.loads(line[7:]) for line in lines if line.startswith('STEADY ')]
        ok = status == 0
        if name == 'speed':
            ok = ok and bool(steady) and steady[-1]['words_s'] > 200
        if name == 'packed':
            bricks = [json.loads(line[5:]) for line in lines if line.startswith('TREE ')]
            ok = ok and len(bricks) == 4 and bricks[0]['graphs'] < 44
        results[name] = dict(exit=status, passed=ok, steady=steady, settings=settings, command=command)
        (root/'summary.json').write_text(json.dumps(results, indent=2))
        print(name, status, 'pass' if ok else 'review', flush=True)
    if any(not result['passed'] for result in results.values()):
        raise SystemExit('Gate failure. Review ' + str(root/'summary.json'))


if __name__ == '__main__':
    main()
