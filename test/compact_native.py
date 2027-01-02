"""Compare the native prefix stack to the Torch traversal on ArborStudio."""
import mlx.core as mx
import numpy as np
import torch

from PrefixWalk import walk, mlx_walk


def check():
    for b in (1, 3, 48):
        for width in (3, 16, 32):
            for c in (4, 81):
                edges = torch.randint(-c//2, c, (b, c, 2))
                roots = torch.randint(-1, c, (b,))
                links = torch.randint(0, 5, (b, c)).eq(1).long()
                edges[0, :4] = torch.tensor([[1, 2], [-1, -1], [1, 3], [-1, -1]])
                roots[0] = 0
                links[0].zero_()
                expected = walk(edges, roots, links, width)
                args = [mx.array(t.numpy()) for t in (edges, roots, links)]
                native = mlx_walk(mx, *args, width)
                np.testing.assert_array_equal(np.array(native), expected.numpy())
    print('Exact native prefix parity across 18 layouts')


if __name__ == '__main__':
    check()
