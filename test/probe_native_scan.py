"""Native MLX smoke test. Requires mlx and a Mac with a Metal device."""
import os

import torch

from BreakPacket import BreakPacket
from MLXTraining import Page
from NativeScan import NativeRuntime


def main():
    os.environ['MODEL_COMPILE'] = 'mlx-native'
    runtime = NativeRuntime(capacity=2)
    # Integers in float32 give an exact multi-tick check across backends.
    state = torch.randint(1, 8, (3, 8), dtype=torch.float32, device='mps')
    sums = torch.zeros_like(state)

    def step(args):
        value, = args
        sums.add_(value)
        return (value + increment,)

    for index, ticks in enumerate((5, 3)):
        increment = torch.randint(1, 4, state.shape, device=state.device).float()
        expected = state.cpu()
        credit = sums.cpu()
        for _ in range(ticks):
            credit = credit + expected
            expected = expected + increment.cpu()
        packet = BreakPacket()
        with packet.training_brick(len(state), state.device, queued=True):
            state, = Page(runtime).repeat(step, (state,), ticks, None, standalone=True)
        assert torch.equal(expected, state.cpu())
        assert torch.equal(credit, sums.cpu())
        assert runtime.last_call['rebuilt'] == (index == 0)
        print(runtime.last_call)


if __name__ == '__main__':
    main()
