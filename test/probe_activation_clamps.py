"""CPU eager diagnostic. Accepts bench_tree_pump arguments. Timings include instrumentation."""
from collections import defaultdict
import json
import os
from pathlib import Path
import sys

import torch
from torch.utils._python_dispatch import TorchDispatchMode

MODULES = frozenset(('Salience.py', 'GraphPump.py', 'SparseGraph.py', 'ConceptSpread.py',
                     'FieldReverse.py', 'SensoryCortex.py'))
OPS = (torch.ops.aten.clamp.default, torch.ops.aten.clamp_min.default,
       torch.ops.aten.clamp_max.default)


class Clamps(TorchDispatchMode):
    """Count bounds that changed floating values, including masked work."""
    def __init__(self):
        super().__init__()
        self.samples = defaultdict(list)

    def __torch_dispatch__(self, op, types, args=(), kwargs=None):
        result = op(*args, **(kwargs or {}))
        if op not in OPS or not args[0].is_floating_point() or not args[0].numel():
            return result
        frame = sys._getframe(1)
        while frame is not None:
            source = Path(frame.f_code.co_filename)
            if source.parent.name == 'bin':
                name = source.name
                if name not in MODULES:
                    break
                x = args[0].detach()
                key = f'{name}:{frame.f_lineno} {frame.f_code.co_name}'
                self.samples[key].append(torch.stack((
                    (result > x).sum().double(), (result < x).sum().double(),
                    x.amin().double(), x.amax().double())))
                break
            frame = frame.f_back
        return result

    def report(self):
        for site, rows in sorted(self.samples.items()):
            values = torch.stack(rows)
            raised, lowered = values[:, :2].sum(0).tolist()
            print('CLAMP', json.dumps(dict(site=site, calls=len(rows),
                  raised=int(raised), lowered=int(lowered),
                  minimum=float(values[:, 2].amin()), maximum=float(values[:, 3].amax()))))


if __name__ == '__main__':
    if os.environ.get('BASICMODEL_DEVICE') != 'cpu' or os.environ.get('MODEL_COMPILE') != 'none':
        raise SystemExit('Set BASICMODEL_DEVICE=cpu MODEL_COMPILE=none for the eager clamp census.')
    from bench_tree_pump import main
    with Clamps() as audit:
        status = main()
    audit.report()
    raise SystemExit(status)
