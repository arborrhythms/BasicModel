"""Paired reconstruction contrasts over all supported Item 1.0 learning cells."""
import argparse
from itertools import product
import json
import math
import os
from pathlib import Path
import secrets
import subprocess
import sys


FLAGS = ('no-backprop', 'sigma-pi-cost-critic', 'bind-target-critic', 'normalize-concepts')


def cells():
    """Keep the historical bit positions for comparison with saved runs."""
    for binding, normalize in product((0, 1), repeat=2):
        flags = ['--sigma-pi-cost-critic']
        if binding:
            flags.append('--bind-target-critic')
        flags.append('--normalize-concepts' if normalize else '--no-normalize-concepts')
        yield f'11{binding}{normalize}', flags


def contrasts(rows):
    # Compare like prefixes only. Keep changed policies in the raw report.
    result = {}
    for i, flag in enumerate(FLAGS):
        pairs = {}
        for key, left in rows.items():
            other = key[:i] + '1' + key[i+1:]
            if key[i] == '1' or other not in rows:
                continue
            matched = True
            changes = []
            for a, b in zip(left, rows[other], strict=True):
                matched &= a['lane_counts'] == b['lane_counts'] and a['words'] == b['words']
                changes.append(b['input_reconstruction'] - a['input_reconstruction'] if matched else None)
            pairs[key] = changes
        result[flag] = pairs
    return result


def binding_interaction(effects):
    """Extra cost of concept normalization with binding, on common prefixes only."""
    result = {}
    normalized = effects['normalize-concepts']
    bound = effects['bind-target-critic']
    for key, without in normalized.items():
        if not key.endswith('00') or key[:2] + '10' not in normalized:
            continue
        with_binding = normalized[key[:2] + '10']
        # The third edge connects the two pairs. If it changes admission
        # prefixes, even two internally matched pairs are incomparable.
        result[key[:2]] = [b-a if None not in (a, b, link) else None
                           for a, b, link in zip(without, with_binding, bound[key], strict=True)]
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--trial', type=int)
    p.add_argument('--bricks', type=int, default=2)
    p.add_argument('--batch-size', type=int, default=2)
    p.add_argument('--depth', type=int, default=2)
    p.add_argument('--cells', nargs='+', choices=[k for k, _ in cells()],
                   help='limit paired runs to named cells in flag order')
    a = p.parse_args()
    trial = a.trial if a.trial is not None else secrets.randbits(32)
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    report = dict(flags=FLAGS, trial=trial, commands={}, rows={}, failed={})
    for key, flags in cells():
        if a.cells and key not in a.cells:
            continue
        command = ['test/bench_tree_pump.py', '--seed', str(trial), '--batch-size', str(a.batch_size),
                   '--bricks', str(a.bricks), '--sentences-per-brick', str(a.depth),
                   '--member-streams', str(out/'members.pt'), *flags]
        report['commands'][key] = command
        log = out/(key+'.log')
        with log.open('w') as f:
            status = subprocess.call([sys.executable, *command], env=dict(os.environ,
                PYTHONHASHSEED=str(trial), PYTHONPATH='bin:test', BASIC_AUTOLOAD='0'),
                cwd=Path(__file__).resolve().parents[1], stdout=f, stderr=subprocess.STDOUT)
        rows = [json.loads(s[5:]) for s in log.read_text().splitlines() if s.startswith('TREE ')]
        if status or len(rows) != a.bricks or not all(math.isfinite(r['input_reconstruction']) for r in rows):
            report['failed'][key] = status or 1
        else:
            report['rows'][key] = rows
        print(key, status, [r['input_reconstruction'] for r in rows], flush=True)
        report['delta'] = contrasts(report['rows'])
        report['bind_x_normalize'] = binding_interaction(report['delta'])
        (out/'results.json').write_text(json.dumps(report, indent=2)+'\n')
    return int(bool(report['failed']))


if __name__ == '__main__':
    sys.exit(main())
