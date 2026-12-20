"""Training that ends when it stops improving, and not after a fixed count."""


def train_to_plateau(step, *, window=100, improvement=.01, solved=1e-6, limit=20000):
    """Call ``step()``, which trains once and returns its loss, until the best
    loss has improved by less than the share ``improvement`` over a whole
    ``window``, or is below ``solved``. Returns the count of steps. Reaching
    ``limit`` is a failure: the loss was still falling."""
    best = mark = float('inf')
    for count in range(1, limit + 1):
        best = min(best, float(step()))
        if best < solved:
            return count
        if count % window == 0:
            if best > (1. - improvement) * mark:
                return count
            mark = best
    raise AssertionError(f'no plateau after {limit} steps: the best loss is {best}')
