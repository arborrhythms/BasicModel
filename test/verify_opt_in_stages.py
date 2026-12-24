"""Run isolated opt-in audits sequentially and fail on unsupported schedules."""
import argparse
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def commands(trial, batches, bricks, mps):
    yield 'expectation', ['-m','pytest','-q','test/test_item10_expectation_audit.py']
    yield 'isolation', ['-m','pytest','-q','test/test_per_batch_state_isolation.py',
                        'test/test_concept_geometry.py::test_sparse_multi_order_encoding_matches_unpacked_per_order',
                        'test/test_item18_round_c_continuation.py::test_percept_start_and_candidate_centroid_ignore_higher_orders']
    for b in batches:
        args = ['--batch-size', str(b), '--sentences-per-brick', '2', '--bricks', str(bricks),
                '--sigma-pi-cost-critic', '--seed', str(trial), '--require-warm']
        # Projection is part of the single pump. Cross the two remaining
        # opt-ins on the same input and random stream.
        for name, flags in [('base', []), ('placement', ['--activation-placement']),
                            ('sensory', ['--sensory-field']),
                            ('combined', ['--sensory-field', '--activation-placement'])]:
            yield f'{name}-b{b}', ['test/bench_tree_pump.py', *args, *flags]
        yield f'producer-b{b}', ['test/probe_brick_host_boundary.py','--tree-pump','--queue-audit',
                               '--decomposition-audit', '--solve-audit', *(['--aten-census'] if mps else []),
                               *args, '--activation-placement']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--batch', type=int, nargs='+', default=[4,8])
    parser.add_argument('--bricks', type=int, default=4)
    parser.add_argument('--trial', type=int)
    parser.add_argument('--only', nargs='+')
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(exist_ok=False, parents=True)
    trial = args.trial if args.trial is not None else secrets.randbits(32)
    env = dict(os.environ, BASIC_AUTOLOAD='0', PYTHONPATH='bin:test', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    mps = env.get('BASICMODEL_DEVICE') == 'mps'
    jobs = dict(commands(trial, args.batch, args.bricks, mps))
    if args.only and set(args.only) - jobs.keys():
        parser.error('unknown check')
    report = {}
    for name in args.only or jobs:
        command = jobs[name]
        log = out/(name+'.log')
        environment = dict(env)
        if name.startswith('producer'):
            environment['MODEL_COMPILE'] = 'none'
        with log.open('w') as stream:
            code = subprocess.call([sys.executable, *command], env=environment, cwd=ROOT,
                                   stdout=stream, stderr=subprocess.STDOUT)
        rows = [json.loads(line[5:]) for line in log.read_text().splitlines() if line.startswith('TREE ')]
        if command[0].startswith('test/') and len(rows) != args.bricks:
            code = code or 1
        report[name] = dict(command=command, exit=code, bricks=rows)
        (out/'report.json').write_text(json.dumps(report, indent=2)+'\n')
        print(name, code, flush=True)
    if any(job['exit'] for job in report.values()):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
