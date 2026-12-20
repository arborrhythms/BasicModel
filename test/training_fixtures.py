"""Training that ends when it stops improving, and not after a fixed count."""
import torch


def train_to_plateau(step, model=None, *, window=300, improvement=.01, solved=1e-6, limit=20000):
    """Call ``step()``, which trains once and returns the loss it found, until
    the best loss has improved by less than the share ``improvement`` over a
    whole ``window``, or is below ``solved``. ``model``, where given, is left
    with the weights that had the best loss: a step may have thrown the last
    ones off. Returns the count of steps. Reaching ``limit`` is a failure:
    the loss was still falling."""
    weights = [] if model is None else list(model.parameters())
    best = mark = float('inf')
    kept = None

    def done(count):
        with torch.no_grad():
            for weight, value in zip(weights, kept or ()):
                weight.copy_(value)
        return count

    for count in range(1, limit + 1):
        # The loss is that of the weights before the step.
        before = [weight.detach().clone() for weight in weights]
        loss = float(step())
        if loss < best:
            best, kept = loss, before
        if best < solved:
            return done(count)
        if count % window == 0:
            if best > (1. - improvement) * mark:
                return done(count)
            mark = best
    raise AssertionError(f'no plateau after {limit} steps: the best loss is {best}')
