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


class BudgetedAdam:
    """Adam for a model that holds budgeted products (Alec, 2026-12-22).

    A free ``Pi4`` gives each product an exponent budget of one over all its
    inputs. Adam moves every exponent by about ``lr`` a step whatever its
    gradient, so one step moves a product's mass by ``lr * fan_in``: several
    budgets at once for a wide product. The stored mass then leaves the
    budget, the product reads its exponents by their proportions only, and
    every later step is divided by the mass that has gathered.

    Here the exponents of a free ``Pi4`` take an exponentiated-gradient step
    on the budget instead: each is multiplied by ``exp(-rate * g)``, ``g`` its
    gradient as a share of the product's largest, and a product whose mass
    passes one is divided back to one. A step moves a product by at most
    ``rate`` of itself, whatever its fan-in. Every other weight takes Adam's
    step at ``lr``."""

    def __init__(self, model, lr, rate=.05):
        from SigmaPi4 import Pi4
        self.exponents = [pi.raw for pi in model.modules() if isinstance(pi, Pi4) and pi.free]
        held = {id(weight) for weight in self.exponents}
        self.adam = torch.optim.Adam([w for w in model.parameters() if id(w) not in held], lr=lr)
        self.rate = rate

    def zero_grad(self):
        self.adam.zero_grad()
        for weight in self.exponents:
            weight.grad = None

    @torch.no_grad()
    def step(self):
        self.adam.step()
        for weight in self.exponents:
            if weight.grad is None:
                continue
            # The exponent is the magnitude: its gradient has the weight's sign.
            slope = weight.grad * torch.where(weight < 0, -1., 1.)
            share = slope / slope.abs().amax(-2, keepdim=True).clamp_min(1e-12)
            grown = weight.abs() * torch.exp(-self.rate * share)
            weight.copy_(grown / grown.sum(-2, keepdim=True).clamp_min(1.))
