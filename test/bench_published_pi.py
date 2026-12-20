"""Matched B=48 shape diagnostic. Per-call CPU timing, not end-to-end Metal time."""
import argparse
import statistics
import time
import torch
from Layers import EPS_LOG
from SparseGraph import activation_products, product_support


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--compile', action='store_true')
    args = parser.parse_args()
    # Stand-in sizes isolate the paired occupied-column contraction.
    weights = torch.rand(24, 2048)
    ids = torch.arange(32)[:, None].expand(32, 48).contiguous()
    source = torch.rand(32, 48, 17, 2)
    source[0] = 0
    for narrow in (0, 8):
        support, minimum = product_support(weights, narrow)
        packed = torch.stack((weights.T, support.T), 1)
        old = support, minimum, False, packed
        floor = weights.new_tensor(EPS_LOG).log()
        cached = *old, floor, weights[narrow:].sum(1)*floor
        fn = torch.compile(activation_products, fullgraph=True) if args.compile else activation_products
        def run(layout):
            return fn(source, ids, weights, narrow, True, layout)
        for a, b in zip(run(old), run(cached), strict=True):
            torch.testing.assert_close(a, b)
        trials = [[], []]
        for i in range(22):
            for j in (i%2, 1-i%2):
                start = time.perf_counter()
                run((old, cached)[j])
                trials[j].append((time.perf_counter()-start)*1000)
        print(dict(narrow=narrow, per_call_ms=[statistics.median(t[2:]) for t in trials]))


if __name__ == '__main__':
    main()
