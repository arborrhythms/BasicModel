"""Sequential native MLX flag sweep. Run from BasicModel on ArborStudio."""
import argparse
import itertools
import json
import math
import os
from pathlib import Path
import subprocess
import sys


def cases():
    for step, every, fuse, cache, wired in itertools.product(
            (1, 2, 4, 8), (4, 8, 16, 32), (None, 8), (128, 1024, 0), (None, 512, 1024)):
        flags = dict(MODEL_COMPILE='mlx-native', BASICMODEL_MLX_LAYOUT_CAPACITY='64',
                     BASICMODEL_MLX_SUPERSTEP=str(step), BASICMODEL_MLX_EVAL_EVERY=str(every),
                     BASICMODEL_MLX_CACHE_LIMIT_MIB=str(cache))
        if fuse:
            flags['MLX_MAX_FUSE_DISTANCE'] = str(fuse)
        if wired:
            flags['BASICMODEL_MLX_WIRED_LIMIT_MIB'] = str(wired)
        yield flags


def environment(flags):
    clean = {k: v for k, v in os.environ.items()
             if not k.startswith(('BASICMODEL_MLX_', 'MLX_'))
             and k not in ('BASICMODEL_MPS_KEEP_CACHE', 'BASICMODEL_PROFILE_STAGES')}
    return {**clean, **flags}


def receipt(lines, status):
    try:
        # The prewarm child emits REHEARSAL. Accept only a complete measurement.
        steady, = [json.loads(line[7:]) for line in lines if line.startswith('STEADY ')]
        speed = steady['words_s']
        valid = (status == 0 and math.isfinite(speed) and speed > 0 and steady['bricks'] == 9
                 and all(steady[key] == 0 for key in ('graphs', 'program_rebuilds', 'mlx_rebuilds')))
    except (ValueError, TypeError, KeyError):
        steady, valid = None, False
    return dict(exit=status, steady=steady, valid=valid, above_target=valid and speed > 200)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--start', type=int, default=0, help='zero-based case index')
    parser.add_argument('--count', type=int)
    args = parser.parse_args()
    matrix = list(cases())
    end = len(matrix) if args.count is None else args.start + args.count
    if not 0 <= args.start < end <= len(matrix):
        parser.error('case range outside matrix')
    if not args.dry_run:
        if os.getenv('BASICMODEL_DEVICE') != 'mps' or os.getenv('MODEL_AMP') != 'bf16':
            parser.error('explicit BASICMODEL_DEVICE=mps MODEL_AMP=bf16 required')
        args.out.mkdir(parents=True, exist_ok=False)
    command = [sys.executable, 'test/bench_tree_pump.py', '--batch-size', '48',
               '--sentences-per-brick', '4', '--bricks', '10', '--no-backprop',
               '--sigma-pi-cost-critic', '--prewarm-native', '--require-warm', '--seed', '1']
    results = []
    for index in range(args.start, end):
        flags = matrix[index]
        spec = dict(index=index, flags=flags, command=command)
        print(json.dumps(spec), flush=True)
        if args.dry_run:
            continue
        path = args.out / f'{index:03}.log'
        with path.open('w') as log:
            status = subprocess.call(command, env=environment(flags), stdout=log, stderr=subprocess.STDOUT)
        with path.open(errors='replace') as log:
            result = receipt(log, status)
        results.append({**spec, **result})
        best = max((r for r in results if r['valid']), key=lambda r: r['steady']['words_s'], default=None)
        tmp = args.out / 'summary.tmp'
        tmp.write_text(json.dumps(dict(best=best, results=results), indent=2))
        tmp.replace(args.out / 'summary.json')
        print(index, result, flush=True)
    if any(not r['valid'] for r in results):
        raise SystemExit('Invalid measurements. Inspect summary.json and individual logs.')


if __name__ == '__main__':
    main()
