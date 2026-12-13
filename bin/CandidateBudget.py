"""Unit input budgets for the full receptive fields seated in concept space."""
import torch


def simplex(weights):
    """Euclidean projection onto nonnegative powers with unit sum per row."""
    # Translation leaves the projection unchanged. Center before subtracting
    # the threshold so a large shared offset cannot erase the unit allowance.
    centered = weights - weights.amax(1, keepdim=True)
    ordered = centered.sort(dim=1, descending=True).values
    k = torch.arange(1, 1 + weights.shape[1], device=weights.device)
    threshold = ((ordered.cumsum(1) - 1) / k).amax(1, keepdim=True)
    return (centered - threshold).relu()


def _scale(parts):
    """All legal blocks of a Sigma share one signed L1 allowance."""
    mass = sum(part.abs().sum(1, keepdim=True) for part in parts)
    return torch.where(mass > 0, mass, 1.)


@torch.no_grad()
def project(owner, *, updated_only=False):
    """Constrain full rows in place, preserving sparse entries and optimizer state."""
    first = getattr(owner, 'order_zero', None)
    if not hasattr(first, 'full_start'):
        return
    store = owner._concept_allocator.layer(0)
    frozen = owner._frozen_rows()

    def write(layer, block, result):
        if frozen:
            held = [i for i in range(layer.n_candidates) if layer.candidate_start + i in frozen]
            if held:
                result[held] = block[held]
        block.copy_(result)

    for sigma in (first, *store.orders):
        if not hasattr(sigma, 'full_start'):
            continue
        w = sigma.candidate_weight
        if updated_only and w.grad is None:
            continue
        # Other current orders are inaccessible. Do not charge for their
        # reserved storage. Both the bias and delayed inputs are legal.
        if hasattr(sigma, 'source_range'):
            lo, hi = sigma.source_range
            parts = (w[:, lo:hi], w[:, sigma._bias_column:])
        else:
            parts = (w,)
        mass = _scale(parts)
        for block in parts:
            write(sigma, block, block / mass)
    for pi in store.field_pi:
        if not hasattr(pi, 'full_start'):
            continue
        w = pi.candidate_weight
        if updated_only and w.grad is None:
            continue
        write(pi, w, simplex(w))
