"""Isolated Metal probes. These do not report whole-model throughput."""
from statistics import median
from time import perf_counter

import torch


def samples(call, sync, count=100):
    for _ in range(5):
        result = call()
        sync(result)
    times = []
    for _ in range(7):
        start = perf_counter()
        for _ in range(count):
            result = call()
        sync(result)
        times.append((perf_counter() - start) * 1e6 / count)
    return median(times)


@torch.no_grad()
def application():
    from WffCompiler import projection
    from IntensionProcess import apply
    before = torch.randn(48, 8192, 2, device='mps')
    codes = torch.rand(8192, 64, device='mps')
    idea = torch.rand(48, 64, 2, device='mps')
    publish = torch.arange(48, device='mps') % 3 != 0

    def existing():
        delta = projection(None, before, codes, idea, publish)
        value = apply(None, before.transpose(0, 1).unsqueeze(2),
                      delta.transpose(0, 1).unsqueeze(2), combine='max')
        return torch.where(publish[:, None, None], value.squeeze(2).transpose(0, 1), before)

    def direct():
        delta = (idea.transpose(1, 2) @ codes.T).transpose(1, 2)
        return torch.where(publish[:, None, None], torch.maximum(before, delta), before)

    assert torch.equal(existing(), direct())
    for call in (existing, direct):
        print('MPS WFF', call.__name__, samples(call, lambda _: torch.mps.synchronize()), 'us')


def linear_update():
    import mlx.core as mx
    x = mx.random.uniform(shape=(48, 256))
    w = mx.random.uniform(shape=(256, 8))
    target = mx.random.uniform(shape=(48, 8))
    mx.eval(x, w, target)

    def forward(x, w):
        return x @ w

    def update(x, w, y, target):
        return w + (x.T @ (target - y)) / x.shape[0]

    f, u = mx.compile(forward), mx.compile(update)

    def separate(x, w, target):
        y = f(x, w)
        return y, u(x, w, y, target)

    @mx.compile
    def together(x, w, target):
        y = forward(x, w)
        return y, update(x, w, y, target)

    @mx.compile
    def narrow(x, w, target):
        y = forward(x.astype(mx.bfloat16), w.astype(mx.bfloat16)).astype(mx.float32)
        return y, update(x, w, y, target)

    reference = separate(x, w, target)
    for fn in (separate, together, narrow):
        result = fn(x, w, target)
        errors = [mx.max(mx.abs(a - b)).item() for a, b in zip(reference, result)]
        # Synchronize every pair so lazy evaluation cannot drop earlier calls.
        def call():
            mx.eval(*fn(x, w, target))
        print('MLX', fn.__name__, samples(call, lambda _: None), 'us', errors)


if __name__ == '__main__':
    application()
    linear_update()
