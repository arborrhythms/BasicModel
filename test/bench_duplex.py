"""Bounded tensor replay smoke. Exercises transport, not a BasicModel epoch."""
import argparse
import time

import torch
from torch.utils._pytree import tree_map

from ContinuousBrick import Proposal, State, offer, open_ring, replay


def transition(window, state):
    total = window.data.float().sum(1)
    y = total + torch.where(window.reset, 0., state.memory[0])
    updated = State((y,), (state.addresses[0] + window.valid.sum(1),),
                    (state.weights[0] + total.sum(),))
    return Proposal(updated, y, window.valid.any(1), torch.zeros_like(window.reset, dtype=torch.long))


def two(ring):
    return replay(ring, transition, 2)


def preload(device):
    with torch.device(device):
        state = State((torch.zeros(2),), (torch.zeros(2, dtype=torch.long),), (torch.ones(()),))
        ring = open_ring(state, torch.zeros(2, 5, dtype=torch.uint8), torch.zeros(2, 2))
        return offer(ring, torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]]),
                     torch.tensor([[0, 1, 0, 2], [2, 0, 1, 0]]),
                     torch.tensor([4, 4]), ring.written)[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=('cpu', 'mps'), required=True)
    args = parser.parse_args()
    expected = two(preload('cpu'))
    device = args.device
    synchronize = torch.mps.synchronize if device == 'mps' else lambda: None
    ring = preload(device)
    backend = 'inductor' if device == 'mps' else 'eager'
    compiled = torch.compile(two, backend=backend, fullgraph=True, dynamic=False)
    for name, run in [('eager', two), ('compiled', compiled)]:
        run(ring)
        synchronize()
        start = time.perf_counter()
        out = run(ring)
        submitted = time.perf_counter()
        synchronize()
        finished = time.perf_counter()
        cpu = tree_map(lambda t: t.cpu(), out)
        read = time.perf_counter()
        torch.testing.assert_close(cpu, expected, rtol=0, atol=0)
        print(name, 'submit / tail sync / snapshot ms',
              *(round(1000 * dt, 4) for dt in (submitted-start, finished-submitted, read-finished)))


if __name__ == '__main__':
    main()
