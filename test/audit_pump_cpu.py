"""CPU-only reproducer for region guards and mixed-dtype pump boundaries.

Pass either 'regions' or 'bf16' followed by the normal bench_tree_pump arguments.
The former uses Dynamo with an eager backend even if global compilation is off.
The latter changes only the batch autocast context, keeping local math in fp32.
"""
import os
import sys
from unittest.mock import patch

import torch


def main():
    if os.environ.get('BASICMODEL_DEVICE') != 'cpu':
        raise SystemExit('requires BASICMODEL_DEVICE=cpu')
    if sys.argv[1:2] not in (['regions'], ['bf16']):
        raise SystemExit('expected regions or bf16')
    mode = sys.argv.pop(1)
    import bench_tree_pump as bench
    import Models
    import util
    if mode == 'bf16':
        def context(*, scaler=True):
            return torch.autocast('cpu', dtype=torch.bfloat16), None
        with patch.object(Models, 'amp_context', context):
            return bench.main()

    build = bench._build_model_and_data

    def eager(fn, **kw):
        return torch.compile(fn, backend='eager', fullgraph=True, dynamic=kw.get('dynamic'))

    def regions(*args):
        model, opt, device = build(*args)
        with patch.object(util, 'compile', eager):
            model._enable_sentence_regions('eager', 'cpu')
        return model, opt, device

    with patch.object(bench, '_build_model_and_data', regions):
        return bench.main()


if __name__ == '__main__':
    main()
