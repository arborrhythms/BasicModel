"""Run each size in a fresh CPU process. See doc/Testing.md for commands."""
import argparse
import resource
from statistics import median
from time import perf_counter

import torch


def timed(fn, repeats):
    fn()
    times = []
    for _ in range(repeats):
        start = perf_counter()
        fn()
        times.append(perf_counter() - start)
    return median(times)


def roots(batch, concurrent):
    from Memory import STMChunks as C
    from test_item10_root_execution import mixed_bank

    field, tree, deps, executor, store, mtm, names = mixed_bank(batch)
    leaves = tree[C.BUFFER], tree[C.TRUTH], field.previous, field.symbols
    def step():
        out = executor(field, tree, dependencies=deps, ticks=2, concurrent=concurrent)
        loss = sum(t.values.sum() + t.symbols.sum() for t in out.history)
        return out, torch.autograd.grad(loss, leaves)

    out, _ = step()
    assert out.ready.all() and not out.failed.any()
    elapsed = timed(step, 64)
    print(f'B={batch} concurrent={concurrent} ms={elapsed*1000:.4f} roots/s={out.ready.numel()/elapsed:.1f}')


@torch.no_grad()
def placement(n):
    from ConceptPlacement import em_placement_step
    # A represented binary forest with known feasible starting positions.
    codes = torch.rand(n, 16)
    parent = torch.arange(n // 2)
    child = parent + n // 2
    codes[child] *= codes[parent]
    parts = torch.zeros(n, n, dtype=torch.bool)
    parts[parent, child] = True
    def update():
        return em_placement_step(codes, parts=parts, wholes=parts.T)
    assert (update()[child] <= update()[parent]).all()
    elapsed = timed(update, 4)
    print(f'N={n} d=16 ms={elapsed*1000:.4f} rows/s={n/elapsed:.1f}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('task', choices=('serial', 'concurrent', 'placement'))
    parser.add_argument('size', type=int)
    args = parser.parse_args()
    if args.task == 'placement':
        placement(args.size)
    else:
        roots(args.size, args.task == 'concurrent')
    print('ru_maxrss', resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
